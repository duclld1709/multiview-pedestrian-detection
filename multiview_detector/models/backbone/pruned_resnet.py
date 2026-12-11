"""BEVNet's stride-8 dilated ResNet-18 with optional structured channel pruning.

Pruning is structured (whole filters), so the result is a smaller dense network that runs faster
with ordinary cuDNN/TensorRT kernels. Channels are chosen from the ImageNet weights before task
training, then the pruned network is trained end to end:

* block-internal channels (conv1 output / conv2 input): L1 norm of the conv1 filters
  (Li et al., "Pruning Filters for Efficient ConvNets", ICLR 2017);
* stage output channels, which every residual connection of the stage shares: sum of the
  absolute BatchNorm scales that write to them (Liu et al., "Network Slimming", ICCV 2017).

`keep` maps a stage name (layer1..layer4) to the fraction of its channels to keep; a stage kept
at 0 is removed together with everything after it. The configuration only depends on the
channel counts, so a checkpoint rebuilds the same shapes with `pretrained=False` and loads them.
"""
import math

import torch
import torch.nn as nn
import torchvision

from .resnet import _dilate

STAGES = ('layer1', 'layer2', 'layer3', 'layer4')


def _conv(conv, out_idx, in_idx):
    new = nn.Conv2d(len(in_idx), len(out_idx), conv.kernel_size, conv.stride, conv.padding,
                    conv.dilation, bias=conv.bias is not None)
    with torch.no_grad():
        new.weight.copy_(conv.weight[out_idx][:, in_idx])
        if conv.bias is not None:
            new.bias.copy_(conv.bias[out_idx])
    return new


def _bn(bn, idx):
    new = nn.BatchNorm2d(len(idx), bn.eps, bn.momentum)
    with torch.no_grad():
        for name in ('weight', 'bias', 'running_mean', 'running_var'):
            getattr(new, name).copy_(getattr(bn, name)[idx])
    return new


def _keep_count(channels, fraction):
    # Multiples of 8 keep tensor-core friendly shapes.
    return max(8, int(math.ceil(channels * fraction / 8)) * 8) if fraction < 1 else channels


def _prune_stage(stage, in_idx, fraction):
    """Prune one ResNet stage in place. Returns the kept output-channel indices."""
    width = stage[0].bn2.num_features
    out_n = _keep_count(width, fraction)
    importance = sum(block.bn2.weight.detach().abs() for block in stage)
    if stage[0].downsample is not None:
        importance = importance + stage[0].downsample[1].weight.detach().abs()
    out_idx = torch.argsort(importance, descending=True)[:out_n].sort().values
    if stage[0].downsample is None:
        # Identity shortcut: the stage cannot change which channels it carries.
        out_idx = in_idx
    block_in = in_idx
    for block in stage:
        mid_n = _keep_count(block.bn1.num_features, fraction)
        l1 = block.conv1.weight.detach()[:, block_in].abs().sum((1, 2, 3))
        mid_idx = torch.argsort(l1, descending=True)[:mid_n].sort().values
        block.conv1 = _conv(block.conv1, mid_idx, block_in)
        block.bn1 = _bn(block.bn1, mid_idx)
        block.conv2 = _conv(block.conv2, out_idx, mid_idx)
        block.bn2 = _bn(block.bn2, out_idx)
        if block.downsample is not None:
            block.downsample[0] = _conv(block.downsample[0], out_idx, block_in)
            block.downsample[1] = _bn(block.downsample[1], out_idx)
        block_in = out_idx
    return out_idx


def pruned_resnet18(pretrained=True, keep=None):
    """Return (backbone, output_channels). `keep=None` is exactly BEVNet's backbone."""
    keep = {name: float(value) for name, value in (keep or {}).items()}
    unknown = set(keep) - set(STAGES)
    if unknown:
        raise ValueError(f'Unknown ResNet stages to prune: {sorted(unknown)}')
    if any(not 0 <= value <= 1 for value in keep.values()):
        raise ValueError('Stage keep fractions must be within [0, 1]')
    weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = torchvision.models.resnet18(weights=weights)
    _dilate(model.layer3, 1, 2)
    _dilate(model.layer4, 2, 4)
    modules = [model.conv1, model.bn1, model.relu, model.maxpool]
    channels = torch.arange(64)
    for name in STAGES:
        fraction = keep.get(name, 1.0)
        if fraction == 0:
            break
        stage = getattr(model, name)
        if fraction < 1 or len(channels) != stage[0].conv1.in_channels:
            channels = _prune_stage(stage, channels, fraction)
        else:
            channels = torch.arange(stage[0].bn2.num_features)
        modules.append(stage)
    return nn.Sequential(*modules), len(channels)
