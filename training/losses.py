"""BEV heatmap losses, AABL variants, pseudo-label loss and per-view auxiliary losses.

Ported from the `original` branch so the ablation means the same thing as in the thesis runs:

* loss gốc  - MVDet: Gaussian MSE (loss/gaussian_mse.py); MVDeTr/BEVNet: CenterNet focal
  (loss/losses.py FocalLoss, identical to BEVNet's focal_loss).
* AABL      - the code name is `brl`: BRLGaussianMSE (MVDet) and BRLFocalLoss (MVDeTr) with the
  same defaults as their main.py (MVDet pos .1 / confuse .3 / beta .1; MVDeTr pos .1 / confuse .4 /
  beta .05; mirror on).
* PL        - FramePseudoLoss: confidence-weighted BEV loss against projected YOLO boxes,
  'mse' for MVDet and 'focal_logits' for MVDeTr, weight 0.1, normalised per frame.

Every BEV loss takes logits. MSE losses compare sigmoid(logits) with the target: the demo applies
a sigmoid to every detector's output, so MVDet-Lite's map is a probability like the others.
"""
import torch
import torch.nn.functional as F

from multiview_detector.utils.heatmap import focal_loss


def gaussian_mse(logits, target):
    return F.mse_loss(torch.sigmoid(logits.float()), target)


def _brl_mse(x, target, pos_thr, confuse_thr, beta, mirror):
    pos = target >= pos_thr
    bg = ~pos
    confuse = bg & (x.detach() >= confuse_thr)
    easy = bg & ~confuse
    loss = ((x - target).square() * (pos | easy)).sum()
    confuse_target = torch.ones_like(x) if mirror else target
    loss = loss + beta * ((x - confuse_target).square() * confuse).sum()
    return loss / x.numel()


def brl_gaussian_mse(logits, target, pos_thr=0.1, confuse_thr=0.3, beta=0.1, mirror=True):
    """BRLGaussianMSE: background pixels the model already finds likely (possible unlabelled people)
    are pulled toward 1 with weight beta (mirror) instead of being forced to background."""
    return _brl_mse(torch.sigmoid(logits.float()), target, pos_thr, confuse_thr, beta, mirror)


def brl_focal_loss(logits, target, pos_thr=0.1, confuse_thr=0.4, beta=0.05, mirror=True):
    """BRLFocalLoss: CenterNet focal loss whose confident background pixels (target < pos_thr,
    prediction >= confuse_thr) get the positive branch scaled by beta (mirror)."""
    p = torch.sigmoid(logits.float()).clamp(1e-4, 1 - 1e-4)
    pos = target.eq(1).float()
    neg = target.lt(1).float()
    confuse = target.lt(pos_thr).float() * (p.detach() >= confuse_thr).float()
    easy = neg * (1 - confuse)
    neg_weights = (1 - target).pow(4)
    pos_loss = (torch.log(p) * (1 - p).square() * pos).sum()
    neg_loss = (torch.log(1 - p) * p.square() * neg_weights * easy).sum()
    if mirror:
        confuse_loss = (torch.log(p) * (1 - p).square() * confuse).sum()
    else:
        confuse_loss = (torch.log(1 - p) * p.square() * neg_weights * confuse).sum()
    n_pos = pos.sum()
    return -(pos_loss + neg_loss + beta * confuse_loss) / n_pos.clamp(min=1)


def pseudo_loss(logits, target, confidence, kind, weight=0.1):
    """FramePseudoLoss. logits/target/confidence: (B, H, W). Frames without pseudo evidence add 0."""
    if kind == 'mse':
        losses = (confidence * (torch.sigmoid(logits.float()) - target).square()).flatten(1).mean(1)
    else:  # focal_logits
        p = torch.sigmoid(logits.float()).clamp(1e-4, 1 - 1e-4)
        peaks = target.eq(1)
        positive = -(1 - p).square() * p.log()
        negative = -(1 - target).pow(4) * p.square() * (-p).log1p()
        weighted = confidence * torch.where(peaks, positive, negative)
        losses = weighted.flatten(1).sum(1) / peaks.flatten(1).sum(1).clamp_min(1)
    return weight * losses.mean()


BEV_LOSSES = {
    ('mse', False): gaussian_mse,
    ('mse', True): brl_gaussian_mse,
    ('focal', False): focal_loss,
    ('focal', True): brl_focal_loss,
}


# ---------------------------------------------------------------- per-view auxiliary supervision
@torch.no_grad()
def head_foot_target(points, size):
    """MVDet img_classifier targets: head/foot points rasterised at image/4 and blurred with MVDet's
    kernel (covariance 10/4 = 2.5, radius 10), as in demo_org/auxiliary_view.py."""
    height, width = size
    b, n, channels, people, _ = points.shape
    valid = torch.isfinite(points).all(-1) & (points.abs() <= 1).all(-1)
    safe = torch.nan_to_num(points).clamp(-1, 1)
    u = ((safe[..., 0] + 1) * .5 * (width - 1)).round().long()
    v = ((safe[..., 1] + 1) * .5 * (height - 1)).round().long()
    target = torch.zeros((b * n * channels, height * width), device=points.device, dtype=torch.float32)
    target.scatter_add_(1, (v * width + u).reshape(b * n * channels, people),
                        valid.reshape(b * n * channels, people).float())
    target = target.view(b * n * channels, 1, height, width)
    axis = torch.arange(-10, 11, device=points.device, dtype=torch.float32)
    kernel = torch.exp(-axis.square() / (2 * 2.5))
    target = F.conv2d(target, kernel.view(1, 1, 1, 21), padding=(0, 10))
    target = F.conv2d(target, kernel.view(1, 1, 21, 1), padding=(10, 0))
    return target.view(b, n, channels, height, width)


def head_foot_mse(predictions, points, aabl=False):
    """MVDet per-view loss: mean over cameras of the head/foot Gaussian MSE on the raw img_classifier
    output. With AABL the original trainer applies the same BRLGaussianMSE criterion here too."""
    target = head_foot_target(points, predictions.shape[-2:])
    if aabl:
        return _brl_mse(predictions.float(), target, 0.1, 0.3, 0.1, True)
    return F.mse_loss(predictions.float(), target)


@torch.no_grad()
def centernet_targets(boxes, size, image_size, sigma=1.0):
    """MVDeTr get_gt on the stride-8 feature map: Gaussian at floor(foot), fractional offset, bbox wh
    (as demo_org/mvdetr_auxiliary.py). boxes: (B, N, 2 corners, P, 2) normalised, NaN padded."""
    H, W = size
    image_h, image_w = image_size
    scale = boxes.new_tensor([(image_w - 1) / 8., (image_h - 1) / 8.])
    corners = (torch.nan_to_num(boxes.float(), nan=0., posinf=0., neginf=0.) + 1) * .5 * scale
    lower, upper = corners[:, :, 0], corners[:, :, 1]
    foot = torch.stack([(lower[..., 0] + upper[..., 0]) * .5, upper[..., 1]], -1)
    nearest = foot.round()
    foot = torch.where((foot - nearest).abs() < 1e-5, nearest, foot)
    wh = upper - lower
    valid = (torch.isfinite(boxes).all(2).all(-1) & (wh > 0).all(-1)
             & (foot[..., 0] >= 0) & (foot[..., 0] < W) & (foot[..., 1] >= 0) & (foot[..., 1] < H))
    integer = foot.floor().long()
    index = (integer[..., 1] * W + integer[..., 0]).clamp(0, H * W - 1)
    yy = torch.arange(H, device=boxes.device).view(1, 1, 1, H, 1)
    xx = torch.arange(W, device=boxes.device).view(1, 1, 1, 1, W)
    dx = xx - integer[..., 0, None, None]
    dy = yy - integer[..., 1, None, None]
    radius = int(3 * sigma)
    gaussians = torch.exp(-(dx.square() + dy.square()) / (2 * sigma * sigma))
    gaussians *= valid[..., None, None] & (dx.abs() <= radius) & (dy.abs() <= radius)
    return dict(heatmap=gaussians.amax(2, keepdim=True), mask=valid, index=index,
                offset=torch.where(valid[..., None], foot - integer, 0.),
                wh=torch.where(valid[..., None], wh, 0.))


def _regression_l1(prediction, target, indices, mask):
    B, N, C, H, W = prediction.shape
    gathered = prediction.float().flatten(-2).transpose(-1, -2).gather(2, indices[..., None].expand(-1, -1, -1, C))
    weights = mask[..., None].expand_as(gathered).float()
    return F.l1_loss(gathered * weights, target * weights, reduction='sum') / (weights.sum() + 1e-4)


def centernet_view_loss(predictions, boxes, image_size, sigma=1.0, aabl=False):
    """MVDeTr trainer: (focal_heatmap + L1_offset + 0.1 * L1_wh) / N cameras. With AABL the per-view
    heatmap uses the same BRLFocalLoss as the BEV map (offset / wh L1 unchanged)."""
    targets = centernet_targets(boxes, predictions['heatmap'].shape[-2:], image_size, sigma)
    hm = (brl_focal_loss if aabl else focal_loss)(predictions['heatmap'], targets['heatmap'])
    offset = _regression_l1(predictions['offset'], targets['offset'], targets['index'], targets['mask'])
    wh = _regression_l1(predictions['wh'], targets['wh'], targets['index'], targets['mask'])
    n = predictions['heatmap'].shape[1]
    return (hm + offset + .1 * wh) / n
