"""Export demo checkpoints to ONNX: the whole detector, from camera images to the BEV heatmap.

Each demo model offers two files: `<name>.pt` for the PyTorch backends and `<name>.onnx` for
TensorRT FP16. With TensorRT the demo reads only the .onnx file: the graph and the metadata
(camera order, BEV grid, threshold, input size) come from it, and the .pt is not opened. The graph covers the backbone, the calibrated ground projection (`grid_sample`),
the view fusion (concat, mean/max or shadow attention) and the BEV head.

    python -m realtime_demo.export_onnx                      # every checkpoints/*.pt
    python -m realtime_demo.export_onnx mvdet_wave_full.pt  # selected checkpoints

Inputs  images (batch, views, 3, H, W) float16, normalised as the demo feeds PyTorch
        grids  (batch, views, rows, cols, 2) float32, from the scene calibration (-2 = unseen)
Output  logits (batch, 1, rows, cols) float32, before sigmoid

The BEV grid (rows, cols) is fixed by the checkpoint's training grid, which is also the demo's
grid on the checkpoint's own dataset. Calibration stays an input, so camera poses are not baked in.
"""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import sys

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from multiview_detector.models.checkpoint import load_checkpoint, load_detector  # noqa: E402
from multiview_detector.utils.projection import BevGrid  # noqa: E402

FORMAT = 'bevlab-detector-onnx/1'
OPSET = 17  # GridSample needs opset 16 or later.


def onnx_path(checkpoint):
    return Path(checkpoint).with_suffix('.onnx')


def sha256_file(path):
    with Path(path).open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


class _Graph(nn.Module):
    """FP16 images in, FP32 logits out; the weights stay FP32 and TensorRT picks FP16 kernels."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images, grids):
        return self.model(images.float(), grids.float()).float()


def fixed_views(model):
    """Concat fusion binds channels to camera positions, so the camera count is part of the model."""
    return model.n_views if getattr(model, 'fusion', None) == 'concat' else None


def export(checkpoint, output=None):
    """Write the ONNX file for one .pt checkpoint and return its path and metadata."""
    checkpoint = Path(checkpoint)
    output = Path(output) if output else onnx_path(checkpoint)
    ckpt = load_checkpoint(checkpoint)
    model, grid = load_detector(ckpt, torch.device('cpu'))
    views = fixed_views(model) or len(ckpt.get('cams') or ()) or 5
    width, height = ckpt['img_size']
    rows, cols = grid.shape
    images = torch.zeros((1, views, 3, height, width), dtype=torch.float16)
    grids = torch.zeros((1, views, rows, cols, 2), dtype=torch.float32)
    axes = {'images': {0: 'batch', 1: 'views', 3: 'height', 4: 'width'},
            'grids': {0: 'batch', 1: 'views'}, 'logits': {0: 'batch'}}
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f'{output.name}.tmp')
    try:
        with torch.no_grad():
            torch.onnx.export(_Graph(model).eval(), (images, grids), str(temporary), dynamo=False,
                              opset_version=OPSET, input_names=['images', 'grids'],
                              output_names=['logits'], dynamic_axes=axes)
        import onnx
        graph = onnx.load(str(temporary))
        metadata = {
            'format': FORMAT,
            'source': checkpoint.name,
            'source_sha256': sha256_file(checkpoint),
            'architecture': ckpt.get('architecture', 'bevnet'),
            'fusion': str(getattr(model, 'fusion', '')),
            'views': json.dumps(fixed_views(model)),
            'cams': json.dumps(ckpt.get('cams')),
            'grid': json.dumps(vars(grid)),
            'img_size': json.dumps(list(ckpt['img_size'])),
            'thresh': json.dumps(ckpt.get('thresh', .4)),
        }
        onnx.helper.set_model_props(graph, metadata)
        onnx.checker.check_model(graph)
        onnx.save(graph, str(temporary))
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return output, metadata


def read_metadata(path):
    import onnx
    graph = onnx.load(str(path), load_external_data=False)
    metadata = {prop.key: prop.value for prop in graph.metadata_props}
    if metadata.get('format') != FORMAT:
        raise ValueError(f'{Path(path).name} was not written by realtime_demo.export_onnx.')
    return metadata


def check_grid(path, metadata, grid):
    if BevGrid(**json.loads(metadata['grid'])) != grid:
        raise RuntimeError(f'{Path(path).name} covers its training BEV grid; this dataset uses another grid. '
                           'Use the .pt checkpoint with PyTorch for cross-dataset transfer.')


class OnnxDetector:
    """Stand-in for the PyTorch module when the demo runs an ONNX file on its own."""

    def __init__(self, path, metadata):
        self.path, self.metadata = Path(path), metadata
        self.architecture = metadata['architecture']
        self.fusion = metadata['fusion']
        self.n_views = json.loads(metadata['views'])


def load_onnx_detector(path, roi=None, foreign=False, checkpoint=None):
    """(OnnxDetector, scene grid, checkpoint-like dict) for an ONNX file, mirroring load_checkpoint + load_detector.

    With `checkpoint` (the model's .pt, if present) the file must have been exported from those weights,
    so the .pt and .onnx options of one model always run the same network.
    """
    from multiview_detector.models.checkpoint import _scene_grid
    metadata = check_matches(path, checkpoint) if checkpoint is not None else read_metadata(path)
    info = dict(grid=json.loads(metadata['grid']), img_size=tuple(json.loads(metadata['img_size'])),
                thresh=json.loads(metadata['thresh']), cams=json.loads(metadata['cams']),
                architecture=metadata['architecture'])
    _, grid = _scene_grid(info, roi, foreign)
    check_grid(path, metadata, grid)
    return OnnxDetector(path, metadata), grid, info


def check_matches(path, checkpoint, grid=None):
    """Return the metadata of an ONNX file that belongs to this checkpoint and BEV grid, or raise."""
    command = f'python -m realtime_demo.export_onnx {Path(checkpoint).name}'
    if not Path(path).is_file():
        raise RuntimeError(f'Missing {Path(path).name}. Export it with: {command}')
    metadata = read_metadata(path)
    if metadata['source_sha256'] != sha256_file(checkpoint):
        raise RuntimeError(f'{Path(path).name} is older than {Path(checkpoint).name}. Re-export with: {command}')
    if grid is not None:
        check_grid(path, metadata, grid)
    return metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('checkpoints', nargs='*',
                        help='.pt files: names in --folder or paths (default: every *.pt in --folder)')
    parser.add_argument('--folder', type=Path, default=ROOT / 'checkpoints', help='where names are looked up')
    parser.add_argument('--out-dir', type=Path, help='where .onnx files go (default: next to each .pt)')
    parser.add_argument('--name', action='append', default=[],
                        help='output file stem, once per checkpoint, in the same order (default: the .pt stem)')
    args = parser.parse_args(argv)
    sources = [Path(c) if Path(c).is_file() else args.folder / c for c in args.checkpoints]
    sources = sources or sorted(args.folder.glob('*.pt'))
    if not sources:
        parser.error(f'No .pt checkpoints in {args.folder}')
    if args.name and len(args.name) != len(sources):
        parser.error('Give --name once per checkpoint.')
    for i, source in enumerate(sources):
        stem = args.name[i] if args.name else source.stem
        output = (args.out_dir or source.parent) / f'{stem}.onnx'
        path, metadata = export(source, output)
        size = path.stat().st_size / 2 ** 20
        print(f'{path.name}: {metadata["architecture"]} {metadata["fusion"]}, '
              f'grid {json.loads(metadata["grid"])}, {size:.1f} MiB')


if __name__ == '__main__':
    main()
