"""Load detector weights (BEVNet, MVDet-Lite, MVDeTr-Lite) for a calibrated inference scene."""

import torch

from .bevnet import BEVNet
from .lite import ARCHITECTURES
from ..utils.projection import BevGrid

SUPPORTED = ('bevnet', *ARCHITECTURES)


def load_checkpoint(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def _scene_grid(checkpoint, roi, foreign):
    trained_grid = BevGrid(**checkpoint['grid'])
    grid = trained_grid
    if roi is not None and (foreign or grid.x0 > roi.x0 or grid.y0 > roi.y0
                            or grid.x1 < roi.x1 or grid.y1 < roi.y1):
        # Benchmark ROIs are much larger than WaveTrack. Use their usual output grid stride
        # for transferred weights, and use the saved cell size for native weights.
        cell = 4 * roi.cell if foreign else trained_grid.cell
        grid = BevGrid.covering([roi], cell=cell, margin=0)
    return trained_grid, grid


def load_detector(checkpoint, device, *, roi=None, view_count=None, foreign=False):
    """Rebuild the saved architecture on the scene's BEV grid. Returns (model in eval mode, grid)."""
    architecture = checkpoint.get('architecture', 'bevnet')
    if architecture not in SUPPORTED:
        raise ValueError(f'Unsupported checkpoint architecture: {architecture}')
    trained_grid, grid = _scene_grid(checkpoint, roi, foreign)
    state = {k: v for k, v in checkpoint['model'].items() if k not in ('grids', 'valid')}
    aux_view = checkpoint.get('aux_view', any(k.startswith('aux_head.') for k in state))
    if architecture == 'bevnet':
        fusion = checkpoint.get('fusion', 'concat')
        if fusion not in ('meanmax', 'concat'):
            raise ValueError(f'Unsupported BEVNet fusion mode: {fusion}')
        channels = state['reduce.0.weight'].shape[0]
        n_views = None
        if fusion == 'concat':
            n_views, remainder = divmod(state['head.0.weight'].shape[1] - 2, channels + 1)
            if remainder or not n_views or (view_count is not None and n_views != view_count):
                raise ValueError(f'This concat checkpoint requires {n_views} cameras.')
        model = BEVNet(fusion, n_views, grid.shape, channels, pretrained=False, aux_view=aux_view)
    else:
        config = dict(checkpoint.get('model_config', {}))
        config.pop('aux_kind', None)  # early MVDeTr-Lite checkpoints from demo_org
        if (architecture == 'mvdet-lite' and config.get('fusion', 'concat') == 'concat'
                and view_count is not None and config.get('n_views') != view_count):
            raise ValueError(f'This MVDet-Lite checkpoint requires {config.get("n_views")} cameras.')
        model = ARCHITECTURES[architecture](grid_shape=grid.shape, pretrained=False, aux_view=aux_view, **config)
    if grid != trained_grid or 'coords' not in state:
        state['coords'] = model.coords
    model.load_state_dict(state)
    return model.to(device).eval(), grid


def load_bevnet(checkpoint, device, *, roi=None, view_count=None, foreign=False):
    """Backward-compatible name used by the realtime demo; accepts every supported architecture."""
    return load_detector(checkpoint, device, roi=roi, view_count=view_count, foreign=foreign)
