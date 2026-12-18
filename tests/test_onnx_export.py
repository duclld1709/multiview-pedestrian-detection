from pathlib import Path
import tempfile
import unittest

import torch

from multiview_detector.models.lite import build_model
from multiview_detector.utils.projection import BevGrid
from realtime_demo.export_onnx import check_matches, export, read_metadata


GRID = dict(x0=0.0, y0=0.0, x1=1.0, y1=0.8, cell=0.1)


def tiny_checkpoint(path):
    model = build_model('mvdet-lite', BevGrid(**GRID).shape, pretrained=False, fusion='meanmax',
                        feat_ch=8, head_ch=8)
    torch.save(dict(architecture='mvdet-lite', model_config=model.model_config, grid=GRID, img_size=(64, 32),
                    thresh=.4, cams=['Cam1', 'Cam2'], model=model.state_dict()), path)


class OnnxExportTests(unittest.TestCase):
    def test_export_records_source_and_rejects_stale_or_foreign_files(self):
        with tempfile.TemporaryDirectory() as temp:
            checkpoint = Path(temp) / 'mvdet_wave_tiny.pt'
            tiny_checkpoint(checkpoint)
            path, _ = export(checkpoint)
            self.assertEqual(path, checkpoint.with_suffix('.onnx'))
            metadata = read_metadata(path)
            self.assertEqual(metadata['source'], checkpoint.name)
            self.assertEqual(metadata['fusion'], 'meanmax')
            self.assertEqual(check_matches(path, checkpoint, BevGrid(**GRID))['architecture'], 'mvdet-lite')

            import onnx
            graph = onnx.load(str(path))
            self.assertEqual([i.name for i in graph.graph.input], ['images', 'grids'])
            self.assertEqual(graph.graph.input[0].type.tensor_type.elem_type, onnx.TensorProto.FLOAT16)

            with self.assertRaisesRegex(RuntimeError, 'another grid'):
                check_matches(path, checkpoint, BevGrid(**dict(GRID, cell=0.2)))
            tiny_checkpoint(checkpoint)  # new weights: the ONNX file no longer matches
            with self.assertRaisesRegex(RuntimeError, 'older than'):
                check_matches(path, checkpoint, BevGrid(**GRID))
            path.unlink()
            with self.assertRaisesRegex(RuntimeError, 'Missing'):
                check_matches(path, checkpoint, BevGrid(**GRID))


if __name__ == '__main__':
    unittest.main()
