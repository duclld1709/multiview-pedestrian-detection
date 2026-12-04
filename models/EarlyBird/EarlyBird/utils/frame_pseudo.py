"""Frame-level pseudo supervision, independent of detector architecture.

Kept annotations remain supervised. Missing annotation files are unknown, never
background ground truth. Only their BEV heatmap receives pseudo supervision.
This module is mirrored in the five independently runnable model packages.
"""
import json
import math
import os

import torch
from torch import nn
import torch.nn.functional as F


def validate_frame_pseudo(drop_mode, drop_ratio, use_pseudo_labels, weight=0.01):
    if not math.isfinite(weight) or weight < 0:
        raise ValueError('pseudo_loss_weight must be finite and non-negative')
    return drop_mode == 'frame' and drop_ratio > 0 and use_pseudo_labels


def annotation_files(root, anno_dir, include_unlabeled):
    # Only filenames are read from the full set; hidden labels are never loaded.
    directory = os.path.join(root, 'annotations_positions') if include_unlabeled else anno_dir
    return sorted(name for name in os.listdir(directory) if name.endswith('.json'))


def load_annotation(anno_dir, name):
    path = os.path.join(anno_dir, name)
    if not os.path.isfile(path):
        return []
    with open(path, encoding='utf-8') as stream:
        return json.load(stream)


class FramePseudoLoss(nn.Module):
    """Confidence-weighted native BEV loss, normalized independently per frame."""
    def __init__(self, kind='focal_logits', weight=0.01):
        super().__init__()
        if kind not in ('mse', 'focal_logits', 'focal_probs'):
            raise ValueError(f'Unknown frame pseudo loss: {kind}')
        if not math.isfinite(weight) or weight < 0:
            raise ValueError('pseudo_loss_weight must be finite and non-negative')
        self.kind = kind
        self.weight = weight

    def forward(self, prediction, target, confidence):
        if prediction.shape[0] == 0:
            return prediction.sum() * 0
        # Compute logs and reductions in float32 under mixed precision.
        if prediction.dtype in (torch.float16, torch.bfloat16):
            prediction = prediction.float()
        target = target.to(prediction)
        confidence = confidence.to(prediction)
        if target.shape[-2:] != prediction.shape[-2:]:
            size = prediction.shape[-2:]
            target = F.interpolate(target, size=size, mode='nearest')
            confidence = F.interpolate(confidence, size=size, mode='nearest')
        if self.kind == 'mse':
            losses = (confidence * (prediction - target).square()).flatten(1).mean(1)
        else:
            probability = prediction.sigmoid() if self.kind == 'focal_logits' else prediction
            probability = probability.clamp(1e-4, 1 - 1e-4)
            peaks = target.eq(1)
            positive = -(1 - probability).square() * probability.log()
            negative = -(1 - target).pow(4) * probability.square() * (-probability).log1p()
            weighted = confidence * torch.where(peaks, positive, negative)
            losses = weighted.flatten(1).sum(1) / peaks.flatten(1).sum(1).clamp_min(1)
        return self.weight * losses.mean()


def select_supervised(target, output, mask):
    """Slice BEV B and flattened per-camera B*S outputs consistently."""
    batch_size, cameras = target['center_img'].shape[:2]
    selected_target = {key: value[mask.to(value.device)] if torch.is_tensor(value) else value
                       for key, value in target.items()
                       if key not in ('frame_pseudo', 'pseudo_center_bev', 'pseudo_weight_bev')}
    selected_output = {}
    for key, value in output.items():
        if not torch.is_tensor(value):
            selected_output[key] = value
        elif key.startswith('img_'):
            shaped = value.reshape(batch_size, cameras, *value.shape[1:])
            selected_output[key] = shaped[mask.to(value.device)].flatten(0, 1)
        else:
            selected_output[key] = value[mask.to(value.device)]
    return selected_target, selected_output
