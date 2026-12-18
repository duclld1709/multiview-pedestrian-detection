"""Optional CUDA inference backends for the demo."""

from copy import deepcopy
from hashlib import sha256
from importlib.util import find_spec
import json
from pathlib import Path
from uuid import uuid4

import torch


# The backend also picks the model file: PyTorch backends read <name>.pt, TensorRT reads only <name>.onnx.
BACKENDS = {
    'pytorch': 'PyTorch .pt (FP16 on CUDA)',
    'channels_last': 'PyTorch .pt channels-last + cuDNN',
    'tensorrt': 'TensorRT FP16 .onnx',
}
TENSORRT_INSTALL = "Install TensorRT and ONNX in the demo environment (see README)."


def backend_error(name, device, files=None):
    """Why a backend cannot run; `files` = {'pt': Path | None, 'onnx': Path | None} of the model."""
    if files is not None and name == 'tensorrt' and files['onnx'] is None:
        stem = files['pt'].stem
        return f'No {stem}.onnx. Export it with: python -m realtime_demo.export_onnx {stem}.pt'
    if files is not None and name != 'tensorrt' and files['pt'] is None:
        return f'No {files["onnx"].stem}.pt. This model has only the ONNX file.'
    if name == 'pytorch':
        return None
    if device.type != 'cuda':
        return 'This backend requires an NVIDIA CUDA GPU.'
    if name == 'tensorrt' and not all(find_spec(module) for module in ('tensorrt', 'onnx')):
        return TENSORRT_INSTALL
    return None


class Inference:
    def __init__(self, name, model, device, checkpoint, size, cameras, cache_dir, grid=None):
        if error := backend_error(name, device):
            raise ValueError(error)
        self.model = model
        self.tensorrt = None
        if name == 'channels_last':
            self.model = deepcopy(model).to(memory_format=torch.channels_last)
        elif name == 'tensorrt':
            self.tensorrt = TensorRTModel(model, device, checkpoint, size, cameras, cache_dir, grid)
        self.name = name

    def __call__(self, images, grids):
        if self.name == 'channels_last':
            flat = images.flatten(0, 1).contiguous(memory_format=torch.channels_last)
            # cuDNN settings are process-wide. The demo serializes GPU work.
            benchmark = torch.backends.cudnn.benchmark
            limit = torch.backends.cudnn.benchmark_limit
            torch.backends.cudnn.benchmark_limit = 4
            torch.backends.cudnn.benchmark = True
            try:
                return self.model(flat.unflatten(0, images.shape[:2]), grids)
            finally:
                torch.backends.cudnn.benchmark = benchmark
                torch.backends.cudnn.benchmark_limit = limit
        if self.tensorrt is not None:
            return self.tensorrt(images, grids)
        return self.model(images, grids)


class TensorRTModel:
    """The whole detector as one TensorRT FP16 engine, built from an ONNX file.

    The ONNX file (realtime_demo/export_onnx.py) holds backbone, ground projection, view fusion
    and BEV head, so TensorRT runs every step from camera images to the BEV heatmap. The .pt file
    is not read: `model` is the OnnxDetector the engine built from the same file's metadata.
    """
    MAX_BATCH = 8

    def __init__(self, model, device, checkpoint, size, cameras, cache_dir, grid):
        try:
            import tensorrt as trt
        except (ImportError, OSError) as exc:
            raise RuntimeError(f'Could not load TensorRT. {TENSORRT_INSTALL} {exc}') from exc
        from realtime_demo.export_onnx import check_grid, sha256_file

        self.onnx = Path(checkpoint)
        metadata = getattr(model, 'metadata', None)
        if self.onnx.suffix != '.onnx' or metadata is None:
            raise RuntimeError('TensorRT FP16 runs the .onnx model file.')
        check_grid(self.onnx, metadata, grid)
        fixed = json.loads(metadata['views'])
        if fixed is not None and fixed != cameras:
            raise RuntimeError(f'{self.onnx.name} concatenates exactly {fixed} cameras.')
        self.min_views = fixed or 1
        self.logger = trt.Logger(trt.Logger.ERROR)
        self.runtime = trt.Runtime(self.logger)
        self.stream = torch.cuda.Stream(device=device)
        gpu = torch.cuda.get_device_properties(device)
        # Invalidate cached engines when the ONNX file, shape, runtime or GPU changes.
        signature = (2, sha256_file(self.onnx), size, cameras, self.min_views, self.MAX_BATCH,
                     trt.__version__, gpu.name, gpu.major, gpu.minor)
        key = sha256(repr(signature).encode()).hexdigest()[:24]
        cache_dir.mkdir(parents=True, exist_ok=True)
        path = cache_dir / f'{key}.plan'
        self.engine = self.runtime.deserialize_cuda_engine(path.read_bytes()) if path.is_file() else None
        if self.engine is None:
            plan = self._build(trt, size, cameras, grid.shape)
            self.engine = self.runtime.deserialize_cuda_engine(plan)
            if self.engine is None:
                raise RuntimeError('TensorRT could not load the engine it built.')
            temporary = path.with_suffix(f'.{uuid4().hex}.tmp')
            try:
                temporary.write_bytes(plan)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError('TensorRT could not allocate its inference context.')
        expected = {'images': trt.float16, 'grids': trt.float32, 'logits': trt.float32}
        if any(self.engine.get_tensor_dtype(name) != dtype for name, dtype in expected.items()):
            raise RuntimeError('TensorRT engine has unexpected input or output types.')

    def _build(self, trt, size, cameras, bev):
        width, height = size
        builder = trt.Builder(self.logger)
        network = builder.create_network()
        parser = trt.OnnxParser(network, self.logger)
        if not parser.parse_from_file(str(self.onnx)):
            errors = '\n'.join(str(parser.get_error(i)) for i in range(parser.num_errors))
            raise RuntimeError(f'TensorRT could not parse {self.onnx.name}. {errors}')
        config = builder.create_builder_config()
        config.set_flag(trt.BuilderFlag.FP16)
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
        # MVDeTr shadow attention samples, masks with -1e9 and normalises in FP32 under PyTorch AMP too.
        floating = (trt.float32, trt.float16)
        constrained = False
        for i in range(network.num_layers):
            layer = network.get_layer(i)
            if '/shadow.' not in layer.name:
                continue
            outputs = [layer.get_output(j) for j in range(layer.num_outputs)]
            if outputs and all(out.dtype in floating for out in outputs):
                layer.precision = trt.float32
                for j in range(layer.num_outputs):
                    layer.set_output_type(j, trt.float32)
                constrained = True
        if constrained:
            config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
        profile = builder.create_optimization_profile()
        rows, cols = bev
        low, opt, high = (1, self.min_views), (1, cameras), (self.MAX_BATCH, cameras)
        profile.set_shape('images', (*low, 3, height, width), (*opt, 3, height, width), (*high, 3, height, width))
        profile.set_shape('grids', (*low, rows, cols, 2), (*opt, rows, cols, 2), (*high, rows, cols, 2))
        config.add_optimization_profile(profile)
        plan = builder.build_serialized_network(network, config)
        if plan is None:
            raise RuntimeError(f'TensorRT could not build an FP16 engine from {self.onnx.name}.')
        return bytes(plan)

    def _run(self, images, grids):
        images = images.to(torch.float16).contiguous()
        grids = grids.to(torch.float32).contiguous()
        if images.data_ptr() % 256:
            images = images.clone()
        if grids.data_ptr() % 256:
            grids = grids.clone()
        if not (self.context.set_input_shape('images', tuple(images.shape))
                and self.context.set_input_shape('grids', tuple(grids.shape))):
            raise RuntimeError('TensorRT rejected the input shape.')
        logits = images.new_empty(tuple(self.context.get_tensor_shape('logits')), dtype=torch.float32)
        if not all(self.context.set_tensor_address(name, tensor.data_ptr())
                   for name, tensor in (('images', images), ('grids', grids), ('logits', logits))):
            raise RuntimeError('TensorRT rejected the input or output buffer.')
        if not self.context.execute_async_v3(self.stream.cuda_stream):
            raise RuntimeError('TensorRT execution failed.')
        return logits, images, grids

    def __call__(self, images, grids):
        producer = torch.cuda.current_stream(images.device)
        self.stream.wait_stream(producer)
        outputs = []
        with torch.cuda.stream(self.stream):
            for start in range(0, images.shape[0], self.MAX_BATCH):
                part = slice(start, start + self.MAX_BATCH)
                outputs.append(self._run(images[part], grids[part]))
        producer.wait_stream(self.stream)
        for tensors in outputs:
            for tensor in tensors:
                tensor.record_stream(producer)
        logits = [tensors[0] for tensors in outputs]
        return logits[0] if len(logits) == 1 else torch.cat(logits)
