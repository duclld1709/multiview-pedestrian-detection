from pathlib import Path
import tempfile
import unittest

from realtime_demo.datasets import checkpoint_dataset, default_checkpoint


class CheckpointSelectionTests(unittest.TestCase):
    def test_native_lite_and_foreign_fallback(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / 'checkpoints'
            folder.mkdir()
            for name in ('mvdet_wavetrack_drop60_aabl_pl.pt', 'wildtrack_lite.pt'):
                (folder / name).touch()
            self.assertEqual(default_checkpoint(temp, 'wavetrack'), 'mvdet_wavetrack_drop60_aabl_pl.pt')
            self.assertEqual(default_checkpoint(temp, 'wildtrack'), 'wildtrack_lite.pt')
            self.assertEqual(default_checkpoint(temp, 'multiviewx'), 'mvdet_wavetrack_drop60_aabl_pl.pt')
            self.assertEqual(checkpoint_dataset('wildtrack_lite.pt'), 'wildtrack')
            self.assertEqual(checkpoint_dataset('bevnet_wave_s4test.pt'), 'wavetrack')
            self.assertEqual(checkpoint_dataset('mvdet_wavetrack_drop60.onnx'), 'wavetrack')
            self.assertEqual(checkpoint_dataset('mvdet_multiviewx.pt'), 'multiviewx')
            (folder / 'mvdet_wildtrack.pt').touch()
            self.assertEqual(default_checkpoint(temp, 'wildtrack'), 'mvdet_wildtrack.pt')
            (folder / 'mvdet_wavetrack.pt').touch()
            self.assertEqual(default_checkpoint(temp, 'wavetrack'), 'mvdet_wavetrack.pt')

    def test_missing_checkpoint_has_actionable_error(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(ValueError, 'No checkpoint for Wildtrack'):
                default_checkpoint(temp, 'wildtrack')


if __name__ == '__main__':
    unittest.main()
