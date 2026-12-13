import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from multiview_detector.models.backbone.pruned_resnet import pruned_resnet18
from multiview_detector.models.backbone.resnet import resnet18
from multiview_detector.models.checkpoint import load_detector
from multiview_detector.models.lite import MVDeTrLite, MVDetLite, build_model
from multiview_detector.utils.heatmap import focal_loss
from realtime_demo.datasets import checkpoint_dataset
from training.labels import chronological_split, drop_instances, drop_nested, fill_group_quota
from training.losses import brl_focal_loss, brl_gaussian_mse, gaussian_mse


class PruningTests(unittest.TestCase):
    def test_unpruned_backbone_is_bevnet_backbone(self):
        torch.manual_seed(0)
        pruned, channels = pruned_resnet18(False, None)
        reference = resnet18(False)
        reference.load_state_dict(pruned.state_dict())
        x = torch.randn(1, 3, 48, 64)
        self.assertEqual(channels, 512)
        self.assertTrue(torch.equal(pruned.eval()(x), reference.eval()(x)))

    def test_structured_pruning_keeps_selected_filters(self):
        full, _ = pruned_resnet18(False, None)
        torch.manual_seed(0)
        half, channels = pruned_resnet18(False, {'layer4': .5})
        self.assertEqual(channels, 256)
        self.assertEqual(half[-1][0].conv1.out_channels, 256)
        self.assertEqual(half(torch.randn(1, 3, 48, 64)).shape[1], 256)
        dropped, channels = pruned_resnet18(False, {'layer4': 0})
        self.assertEqual(channels, 256)
        self.assertEqual(len(dropped), len(full) - 1)

    def test_pruned_weights_are_slices_of_the_original(self):
        torch.manual_seed(1)
        import torchvision
        source = torchvision.models.resnet18()
        torch.manual_seed(1)
        pruned, _ = pruned_resnet18(False, {'layer4': .5})
        conv = pruned[-1][0].conv1
        original = source.layer4[0].conv1.weight
        # Every kept filter is one of the original filters, unchanged.
        for row in conv.weight:
            self.assertTrue(any(torch.equal(row, candidate) for candidate in original))


class LiteModelTests(unittest.TestCase):
    def setUp(self):
        self.images = torch.randn(1, 3, 3, 64, 96)
        self.grids = torch.rand(1, 3, 12, 16, 2) * 2 - 1

    def test_forward_and_demo_reload(self):
        for model in (MVDetLite(3, (12, 16), pretrained=False, aux_view=True, backbone_keep={'layer4': .5}),
                      MVDeTrLite((12, 16), pretrained=False, aux_view=True, backbone_keep={'layer4': .5})):
            model.eval()
            with torch.no_grad():
                logits = model(self.images, self.grids)
            self.assertEqual(logits.shape, (1, 1, 12, 16))
            checkpoint = {'model': model.state_dict(), 'architecture': model.architecture,
                          'model_config': model.model_config, 'aux_view': True, 'fusion': model.fusion,
                          'grid': dict(x0=0, y0=0, x1=1.6, y1=1.2, cell=.1)}
            loaded, grid = load_detector(checkpoint, 'cpu')
            self.assertEqual(grid.shape, (12, 16))
            with torch.no_grad():
                self.assertTrue(torch.allclose(loaded(self.images, self.grids), logits, atol=1e-6))

    def test_mvdet_lite_requires_its_camera_count(self):
        model = build_model('mvdet-lite', (12, 16), pretrained=False, n_views=4)
        with self.assertRaisesRegex(ValueError, 'exactly 4 cameras'):
            model(self.images, self.grids)


class LabelTests(unittest.TestCase):
    def test_chronological_split(self):
        train, test = chronological_split(range(0, 870 * 30, 30), 0.8)
        self.assertEqual((len(train), len(test)), (696, 174))
        self.assertLess(train[-1], test[0])
        self.assertEqual(chronological_split([3, 1, 2], 1.0), ([1, 2, 3], []))

    def test_drop_matches_original_simulation(self):
        people = [{'positionID': i} for i in range(10)]
        kept, hidden = drop_instances(people, .6, 13080, seed=1)
        self.assertEqual((len(kept), len(hidden)), (4, 6))
        rng = np.random.default_rng(np.random.SeedSequence([1, 13080, 600]))
        expected = set(rng.choice(10, size=6, replace=False).tolist())
        self.assertEqual({p['positionID'] for p in hidden}, expected)
        self.assertEqual(drop_instances(people, .6, 13080, seed=1), (kept, hidden))
        self.assertEqual(drop_instances(people, 0, 5), (people, []))


class LossTests(unittest.TestCase):
    def test_group_quota_is_exact_and_splits_at_most_one_group(self):
        self.assertEqual(fill_group_quota([[0, 1, 2], [3], [4, 5]], 3), ([0, 1, 2], 0))
        self.assertEqual(fill_group_quota([[0, 1, 2], [3], [4, 5]], 4), ([0, 1, 2, 3], 0))  # skips [4, 5]
        self.assertEqual(fill_group_quota([[0, 1, 2], [3, 4]], 1), ([0], 1))
        hidden, n_split = fill_group_quota([[0, 1], [2, 3], [4, 5, 6]], 5)
        self.assertEqual((len(hidden), len(set(hidden)), n_split), (5, 5, 1))

    def test_nested_drop_is_a_subset_across_ratios(self):
        people = [{'positionID': i} for i in range(9)]
        kept45, _ = drop_nested(people, .45, 7)
        kept60, _ = drop_nested(people, .60, 7)
        self.assertTrue(all(p in kept45 for p in kept60))

    def test_brl_equals_base_loss_without_confident_background(self):
        target = torch.zeros(2, 8, 8)
        target[:, 4, 4] = 1
        target[:, 3:6, 3:6] = torch.maximum(target[:, 3:6, 3:6], torch.tensor(.5))
        logits = torch.full((2, 8, 8), -4.0)  # sigmoid ~ 0.018 < confuse thresholds
        self.assertTrue(torch.allclose(brl_focal_loss(logits, target), focal_loss(logits, target)))
        self.assertTrue(torch.allclose(brl_gaussian_mse(logits, target), gaussian_mse(logits, target)))

    def test_brl_pulls_confident_background_up(self):
        target = torch.zeros(1, 8, 8)
        target[0, 1, 1] = 1
        logits = torch.full((1, 8, 8), -4.0, requires_grad=True)
        with torch.no_grad():
            logits[0, 6, 6] = 2.0  # confident prediction with no label: possibly a missing person
        brl_focal_loss(logits, target).backward()
        self.assertLess(logits.grad[0, 6, 6].item(), 0)  # gradient descent raises it
        logits.grad = None
        focal_loss(logits, target).backward()
        self.assertGreater(logits.grad[0, 6, 6].item(), 0)  # plain focal suppresses it


class CheckpointNameTests(unittest.TestCase):
    def test_lite_names_belong_to_their_dataset(self):
        self.assertEqual(checkpoint_dataset('mvdetr_wave_full.pt'), 'wavetrack')
        self.assertEqual(checkpoint_dataset('mvdet_wave_drop60_aabl_pl.pt'), 'wavetrack')
        self.assertIsNone(checkpoint_dataset('mvdetr_lite.pt'))


if __name__ == '__main__':
    unittest.main()
