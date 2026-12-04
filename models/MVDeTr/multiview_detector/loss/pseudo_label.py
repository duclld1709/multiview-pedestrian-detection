from .frame_pseudo import FramePseudoLoss


class PseudoLabelLoss(FramePseudoLoss):
    def __init__(self, weight=0.01):
        super().__init__('focal_logits', weight)
