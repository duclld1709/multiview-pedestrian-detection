"""MVDet-Lite and MVDeTr-Lite: the two reference detectors rebuilt on BEVNet's pipeline.

Both keep BEVNet's interface (`backbone`, `reduce`, `ground_logits`, `forward`) so the realtime demo
and its TensorRT backend run them unchanged, and share BEVNet's input pipeline: a stride-8 dilated
ResNet-18 (optionally structurally pruned), calibrated `grid_sample` projection to a metric BEV grid,
BEV coordinate channels and a single-channel heatmap logit.

What makes each one the method it is named after:

MVDet-Lite (Hou et al., ECCV 2020, "Multiview Detection with Feature Perspective Transformation")
    * per-view feature maps projected to the ground and **concatenated** in camera order (fixed number
      of cameras), plus a 2-channel coordinate map. `fusion='meanmax'` swaps this for BEVNet's
      visibility-masked mean + max + view count, which accepts any number and order of cameras;
    * the 3-layer dilated (1, 2, 4) convolutional ground classifier;
    * MVDet's per-view head/foot image classifier (Conv1x1 -> 64 -> 2) as auxiliary supervision;
    * Gaussian MSE heatmap loss (trainer side).

MVDeTr-Lite (Hou & Zheng, ACM MM 2021, "Multiview Detection with Shadow Transformer")
    * projected per-view features fused by **shadow attention**: deformable sampling of every view's
      own BEV feature map, offsets/weights conditioned on the query, the view and its projection;
    * MVDeTr's per-view CenterNet auxiliary heads (foot heatmap, offset, bbox size);
    * CenterNet focal heatmap loss (trainer side).

The "lite" part is the channel budget (bottleneck, head width, attention layers) and the optional
pruned backbone, chosen so that inference is at least as fast as BEVNet on the same GPU.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .backbone.pruned_resnet import pruned_resnet18
from .bevnet import BEVNet
from ..utils.projection import BevGrid


def _coords(grid_shape):
    rows, cols = grid_shape or BevGrid().shape
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, rows), torch.linspace(-1, 1, cols), indexing='ij')
    return torch.stack([xx, yy])[None]  # (1, 2, rows, cols)


class _LiteBase(BEVNet):
    """Shares BEVNet's forward / auxiliary / projection code; builds its own modules."""
    architecture = None

    def __init__(self, grid_shape, feat_ch, backbone_keep, pretrained, aux_view):
        nn.Module.__init__(self)
        self.backbone, self.backbone_ch = pruned_resnet18(pretrained, backbone_keep)
        self.reduce = nn.Sequential(nn.Conv2d(self.backbone_ch, feat_ch, 1), nn.ReLU(inplace=True))
        self.register_buffer('coords', _coords(grid_shape))
        self.aux_view = aux_view
        self.n_views = None


class MVDetLite(_LiteBase):
    architecture = 'mvdet-lite'

    def __init__(self, n_views=5, grid_shape=None, feat_ch=32, head_ch=128, backbone_keep=None,
                 pretrained=True, aux_view=False, fusion='concat'):
        if fusion not in ('concat', 'meanmax'):
            raise ValueError(f'Unsupported MVDet-Lite fusion mode: {fusion}')
        if (fusion == 'concat' and n_views < 1) or feat_ch < 1 or head_ch < 1:
            raise ValueError('n_views, feat_ch and head_ch must be positive')
        super().__init__(grid_shape, feat_ch, backbone_keep, pretrained, aux_view)
        self.fusion, self.n_views = fusion, n_views if fusion == 'concat' else None
        self.model_config = dict(n_views=self.n_views, feat_ch=feat_ch, head_ch=head_ch,
                                 backbone_keep=dict(backbone_keep or {}), fusion=fusion)
        fused_ch = n_views * feat_ch if fusion == 'concat' else 2 * feat_ch + 1  # mean, max, view count
        # MVDet map_classifier: 3x3 convs with dilation 1, 2, 4.
        self.head = nn.Sequential(
            nn.Conv2d(fused_ch + 2, head_ch, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(head_ch, head_ch, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
            nn.Conv2d(head_ch, 1, 3, padding=4, dilation=4),
        )
        nn.init.constant_(self.head[-1].bias, -2.19)
        # MVDet img_classifier: head and foot heatmaps at image / 4.
        self.aux_kind = 'mvdet'
        self.aux_head = nn.Sequential(nn.Conv2d(self.backbone_ch, 64, 1), nn.ReLU(inplace=True),
                                      nn.Conv2d(64, 2, 1, bias=False)) if aux_view else None

    def fuse_views(self, bev, valid, grids):
        if self.fusion == 'meanmax':
            return super().fuse_views(bev, valid, grids)  # BEVNet's masked mean + max + view count
        if bev.shape[1] != self.n_views:
            raise ValueError(f'MVDet-Lite concatenates exactly {self.n_views} cameras in calibration order; '
                             f'got {bev.shape[1]}')
        return bev.flatten(1, 2)


class ShadowAttention(nn.Module):
    """One shadow-transformer block on projected per-view BEV features (native PyTorch)."""

    def __init__(self, channels=48, heads=4, points=4, radius=12.0):
        super().__init__()
        if channels < 8 or channels % heads or channels % 8 or points < 1 or radius <= 0:
            raise ValueError('channels must be divisible by heads and 8; points/radius must be positive')
        self.channels, self.heads, self.points, self.radius = channels, heads, points, radius
        self.context = nn.Sequential(nn.Conv2d(2 * channels + 4, 32, 1), nn.ReLU())
        self.offset = nn.Conv2d(32, heads * points * 2, 1)
        self.weight = nn.Conv2d(32, heads * points, 1)
        self.value = nn.Conv2d(channels, channels, 1, bias=False)
        self.output = nn.Conv2d(channels, channels, 1)
        self.norm1 = nn.GroupNorm(8, channels)
        self.ffn = nn.Sequential(nn.Conv2d(channels, 2 * channels, 1), nn.GELU(),
                                 nn.Conv2d(2 * channels, channels, 1))
        self.norm2 = nn.GroupNorm(8, channels)
        nn.init.zeros_(self.offset.weight)
        angles = torch.arange(heads) * 2 * math.pi / heads
        directions = torch.stack([angles.cos(), angles.sin()], -1)
        distances = torch.arange(1, points + 1).float() / points * min(4.0, radius * 0.5)
        initial = directions[:, None, :] * distances[None, :, None]
        with torch.no_grad():
            self.offset.bias.copy_(torch.atanh(initial / self.radius).flatten())
        nn.init.zeros_(self.weight.weight)
        nn.init.zeros_(self.weight.bias)

    def forward(self, query, views, valid, geometry, coords):
        B, N, C, H, W = views.shape
        A, K, D = self.heads, self.points, C // self.heads
        q = query[:, None].expand(-1, N, -1, -1, -1)
        xy = coords[:, None].expand(B, N, -1, -1, -1).to(views.dtype)
        context = self.context(torch.cat([q, views, geometry, xy], 2).flatten(0, 1))
        offsets = self.offset(context).view(B * N, A, K, 2, H, W)
        offsets = offsets.permute(0, 1, 4, 5, 2, 3).float().tanh() * self.radius
        # FP32 coordinates and sampling keep sub-cell precision under AMP.
        base = coords.permute(0, 2, 3, 1)[:, None, :, :, None, :]
        scale = offsets.new_tensor([2 / max(W - 1, 1), 2 / max(H - 1, 1)])
        sample_grid = (base.float() + offsets * scale).reshape(B * N * A, H, W * K, 2)
        values = self.value((views * valid).flatten(0, 1)).reshape(B * N * A, D, H, W)
        mask = valid.flatten(0, 1).expand(-1, A, -1, -1).reshape(B * N * A, 1, H, W)
        with torch.autocast(query.device.type, enabled=False):
            sampled = F.grid_sample(values.float(), sample_grid, align_corners=True)
            support = F.grid_sample(mask.float(), sample_grid, align_corners=True)
            sampled = sampled / support.clamp_min(1e-6)  # undo attenuation at visibility borders
        sampled = sampled.view(B, N, A, D, H, W, K)
        support = support.view(B, N, A, H, W, K)
        scores = self.weight(context).view(B, N, A, K, H, W).permute(0, 1, 2, 4, 5, 3)
        scores = scores.float().masked_fill(support <= 1e-6, -1e9)
        weights = scores.permute(0, 2, 3, 4, 1, 5).flatten(-2).softmax(-1)
        weights = weights.view(B, A, H, W, N, K).permute(0, 4, 1, 2, 3, 5)
        weights = weights * (support > 1e-6)
        weights = weights / weights.sum((1, 5), keepdim=True).clamp_min(1e-6)
        attended = (sampled * weights[:, :, :, None]).sum((1, 6)).reshape(B, C, H, W)
        query = self.norm1(query + self.output(attended.to(query.dtype)))
        return self.norm2(query + self.ffn(query))


class MVDeTrLite(_LiteBase):
    architecture = 'mvdetr-lite'

    def __init__(self, grid_shape=None, feat_ch=48, layers=2, heads=4, points=4, radius=12.0,
                 head_ch=64, backbone_keep=None, pretrained=True, aux_view=False,
                 checkpoint_attention=True):
        if layers < 1 or heads < 1 or head_ch < 1:
            raise ValueError('layers, heads and head_ch must be positive')
        super().__init__(grid_shape, feat_ch, backbone_keep, pretrained, aux_view)
        self.fusion = 'shadow'
        self.model_config = dict(feat_ch=feat_ch, layers=layers, heads=heads, points=points, radius=radius,
                                 head_ch=head_ch, backbone_keep=dict(backbone_keep or {}))
        self.checkpoint_attention = checkpoint_attention
        self.shadow = nn.ModuleList([ShadowAttention(feat_ch, heads, points, radius) for _ in range(layers)])
        self.head = nn.Sequential(nn.Conv2d(feat_ch + 2, head_ch, 3, padding=1), nn.ReLU(inplace=True),
                                  nn.Conv2d(head_ch, head_ch, 3, padding=2, dilation=2), nn.ReLU(inplace=True),
                                  nn.Conv2d(head_ch, 1, 1))
        nn.init.constant_(self.head[-1].bias, -2.19)
        # MVDeTr outfeat_dim=0: per-view 1x1 CenterNet heads on the bottleneck features.
        self.aux_kind = 'mvdetr'
        self.aux_head = nn.ModuleDict({
            'heatmap': nn.Conv2d(feat_ch, 1, 1),
            'offset': nn.Conv2d(feat_ch, 2, 1),
            'wh': nn.Conv2d(feat_ch, 2, 1),
        }) if aux_view else None
        if aux_view:
            nn.init.constant_(self.aux_head['heatmap'].bias, -2.19)
            nn.init.zeros_(self.aux_head['offset'].bias)
            nn.init.zeros_(self.aux_head['wh'].bias)

    def auxiliary_outputs(self, features, reduced, image_size, aux_size=None):
        if aux_size is not None and tuple(aux_size) != tuple(reduced.shape[-2:]):
            raise ValueError('MVDeTr auxiliary outputs use the stride-8 bottleneck resolution')
        return {key: head(reduced) for key, head in self.aux_head.items()}

    def fuse_views(self, bev, valid, grids):
        query = (bev * valid).sum(1) / valid.sum(1).clamp_min(1)
        geometry = grids.permute(0, 1, 4, 2, 3).to(bev.dtype)
        for layer in self.shadow:
            if self.training and torch.is_grad_enabled() and self.checkpoint_attention:
                query = checkpoint(layer, query, bev, valid, geometry, self.coords, use_reentrant=False)
            else:
                query = layer(query, bev, valid, geometry, self.coords)
        return query


ARCHITECTURES = {'mvdet-lite': MVDetLite, 'mvdetr-lite': MVDeTrLite}


def build_model(architecture, grid_shape, pretrained=True, aux_view=False, **config):
    """Build any detector by its checkpoint architecture name (BEVNet included)."""
    if architecture == 'bevnet':
        fusion = config.pop('fusion', 'meanmax')
        return BEVNet(fusion, config.pop('n_views', None), grid_shape, config.pop('feat_ch', 128),
                      pretrained=pretrained, aux_view=aux_view)
    if architecture not in ARCHITECTURES:
        raise ValueError(f'Unknown architecture: {architecture}')
    return ARCHITECTURES[architecture](grid_shape=grid_shape, pretrained=pretrained, aux_view=aux_view, **config)
