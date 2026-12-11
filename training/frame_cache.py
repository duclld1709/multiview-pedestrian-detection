"""Pre-resized BGR image caches with bounded RAM use during build and training."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import logging
from pathlib import Path
import shutil
import threading
import uuid

import cv2
import numpy as np

log = logging.getLogger('train_lite')


def subset_cache(rec, frames, size, cache_dir, rebuild=False, workers=8):
    """Build once (parallel PNG decode + INTER_AREA resize), then memory-map an uncompressed NPY."""
    paths = [[rec.image_path(k, f) for k in range(len(rec.cams))] for f in frames]
    manifest = {
        'version': 1, 'format': 'BGR uint8', 'resize': 'INTER_AREA', 'size': list(size),
        'frames': list(frames), 'cameras': [c.name for c in rec.cams],
        'source_sizes': [list(c.image_size) for c in rec.cams],
        'sources': [[{'path': str(p.resolve()), 'bytes': (s := p.stat()).st_size,
                     'mtime_ns': s.st_mtime_ns} for p in view] for view in paths],
    }
    signature = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()[:16]
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f'{rec.name}_{size[0]}x{size[1]}_{signature}.npy'
    meta = path.with_suffix('.json')
    shape = (len(frames), len(rec.cams), size[1], size[0], 3)
    if not rebuild and path.is_file() and meta.is_file():
        try:
            if json.loads(meta.read_text(encoding='utf-8')) == manifest:
                images = np.load(path, mmap_mode='r', allow_pickle=False)
                if images.shape == shape and images.dtype == np.uint8:
                    log.info(f'  reuse image cache {path} ({images.nbytes / 2**30:.2f} GiB)')
                    return images
                del images
        except (ValueError, OSError, EOFError):
            log.info(f'  invalid image cache, rebuilding {path}')
    required = int(np.prod(shape))
    if shutil.disk_usage(cache_dir).free < required + 1024**2:
        raise ValueError(f'Image cache requires {required / 2**30:.2f} GiB free space in {cache_dir}')
    log.info(f'  building image cache {path} ({required / 2**30:.2f} GiB); decode/resize happens only here')
    temporary = path.with_name(path.name + f'.{uuid.uuid4().hex}.tmp')
    temp_meta = temporary.with_suffix('.json')
    mapped = None

    def load(item):
        i, k, source = item
        image = cv2.imread(str(source))
        if image is None or (image.shape[1], image.shape[0]) != rec.cams[k].image_size:
            raise ValueError(f'{source}: unreadable image or size differs from calibration')
        mapped[i, k] = cv2.resize(image, size, interpolation=cv2.INTER_AREA)

    try:
        mapped = np.lib.format.open_memmap(temporary, mode='w+', dtype=np.uint8, shape=shape)
        items = [(i, k, source) for i, view in enumerate(paths) for k, source in enumerate(view)]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for done, _ in enumerate(pool.map(load, items), 1):
                if done % 500 == 0 or done == len(items):
                    log.info(f'    cached {done}/{len(items)} images')
        mapped.flush()
        del mapped
        mapped = None  # Close the Windows file mapping before replacing the file.
        temp_meta.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        temporary.replace(path)
        temp_meta.replace(meta)
    finally:
        if mapped is not None:
            del mapped
        temporary.unlink(missing_ok=True)
        temp_meta.unlink(missing_ok=True)
    return np.load(path, mmap_mode='r', allow_pickle=False)


class IndexedImages:
    """A train/val index into a shared array, without copying the full split."""
    def __init__(self, images, indices):
        self.images = images
        self.indices = np.asarray(indices, dtype=np.int64)

    def __getitem__(self, key):
        return self.images[self.indices[key]]

    def __len__(self):
        return len(self.indices)

    @property
    def shape(self):
        return (len(self), *self.images.shape[1:])

    def read_into(self, key, output):
        indices = np.atleast_1d(self.indices[key])
        if hasattr(self.images, 'read_into'):
            self.images.read_into(indices, output)
        else:
            # Copy one frame at a time; advanced indexing would allocate another batch.
            for target, index in zip(output, indices):
                np.copyto(target, self.images[int(index)])


class CachedImages:
    """Read prepared NPY rows into caller-owned buffers without mapping the full file.

    PNG decoding/resizing stays in cache creation. Windows may retain touched mmap
    pages in a process working set; plain buffered-by-the-OS file reads avoid keeping
    the entire dataset mapped in the training process.
    """
    def __init__(self, mapped):
        self.filename = str(mapped.filename)
        self.offset = mapped.offset
        self.shape = mapped.shape
        self.dtype = mapped.dtype
        self.frame_bytes = int(np.prod(self.shape[1:]))*self.dtype.itemsize
        self._files = threading.local()
        mapped._mmap.close()

    def __len__(self):
        return self.shape[0]

    def read_into(self, indices, output):
        indices = np.atleast_1d(indices)
        if (output.shape != (len(indices), *self.shape[1:]) or output.dtype != self.dtype
                or not output.flags.c_contiguous):
            raise ValueError('Cache read buffer must match the selected frame shape, dtype and layout')
        if np.any(indices < 0) or np.any(indices >= len(self)):
            raise IndexError('Image cache frame index out of range')
        if not len(indices):
            return
        stream = getattr(self._files, 'stream', None)
        if stream is None or stream.closed:
            stream = self._files.stream = open(self.filename, 'rb', buffering=0)
        buffer = memoryview(output).cast('B')
        for row, index in enumerate(indices):
            stream.seek(self.offset+int(index)*self.frame_bytes)
            target = buffer[row*self.frame_bytes:(row+1)*self.frame_bytes]
            done = 0
            while done < len(target):
                count = stream.readinto(target[done:])
                if not count:
                    raise OSError(f'Truncated prepared image cache: {self.filename}')
                done += count

    def __getitem__(self, key):
        indices = np.arange(len(self))[key]
        scalar = np.ndim(indices) == 0
        indices = np.atleast_1d(indices)
        output = np.empty((len(indices), *self.shape[1:]), dtype=self.dtype)
        self.read_into(indices, output)
        return output[0] if scalar else output

    def close(self):
        stream = getattr(self._files, 'stream', None)
        if stream is not None:
            stream.close()


def prefetch_batches(batches, validation=False):
    """Double-buffer prepared images: one current batch, one prefetched batch.

    Buffers are reused after the consumer advances the iterator. Consumers must
    finish reading/copying the yielded batch before requesting the next one.
    """
    buffers = [None, None]
    readers = {}

    def read(item, slot):
        data, indices = item
        source = data.va_img if validation else data.tr_img
        if isinstance(source.images, CachedImages):
            readers[id(source.images)] = source.images
        count = len(np.atleast_1d(source.indices[indices]))
        shape = (count, *source.shape[1:])
        buffer = buffers[slot]
        if buffer is None or buffer.shape[1:] != shape[1:] or len(buffer) < count:
            buffer = buffers[slot] = np.empty(shape, dtype=source.images.dtype)
        output = buffer[:count]
        source.read_into(indices, output)
        return data, indices, output

    iterator = iter(batches)
    first = next(iterator, None)
    if first is None:
        return
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix='cached-images') as pool:
        def close_readers():
            for reader in readers.values():
                reader.close()

        try:
            slot = 0
            pending = pool.submit(read, first, slot)
            for item in iterator:
                result = pending.result()
                slot = 1-slot
                pending = pool.submit(read, item, slot)
                yield result
            yield pending.result()
        finally:
            # File streams belong to the worker thread; close them on that thread,
            # including when validation/training exits before exhausting the iterator.
            pool.submit(close_readers).result()
