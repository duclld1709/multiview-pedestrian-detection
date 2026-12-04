from torch import nn


class HeatmapLoss(nn.Module):
    """
    Base heatmap loss (GaussianMSE / BRLGaussianMSE) plus an optional PseudoLabelLoss.

    Returns {'base': ..., 'pseudo': ...}. Without a pseudo module or pseudo inputs the
    base loss runs its original code path and 'pseudo' is 0.
    """

    def __init__(self, base, pseudo=None):
        super().__init__()
        self.base = base
        self.pseudo = pseudo

    def forward(self, x, target, kernel, pseudo_target=None, pseudo_weight=None):
        base = self.base(x, target, kernel)
        pseudo = x.new_zeros(())
        if self.pseudo is not None and pseudo_target is not None:
            pseudo = self.pseudo(x, pseudo_target, pseudo_weight)
        return {'base': base, 'pseudo': pseudo}
