"""Integration checks for warm starts and optimizer-preserving resume."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from .model import ELIC, load_checkpoint
from .train import main


class TrainingTests(unittest.TestCase):
    def test_warm_start_ablation_then_resume(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            generator = np.random.default_rng(17)
            for name in ('train', 'validation'):
                Image.fromarray(generator.integers(1, 255, (384, 384, 3), dtype=np.uint8)).save(root/(name+'.png'))
                (root/(name+'.txt')).write_text(name+'.png\n', encoding='utf-8')
            original = ELIC(width=8)
            initial = root/'initial.pt'
            torch.save(dict(width=8, variant='small', step=10, model=original.state_dict(),
                            **{'lambda': .015}), initial)
            output = root/'last.pt'
            common = ['train', '--train-manifest', str(root/'train.txt'), '--val-manifest',
                      str(root/'validation.txt'), '--output', str(output), '--context-mode',
                      'no_spatial', '--device', 'cpu', '--validate-every', '1']
            with patch('sys.argv', common+['--init-checkpoint', str(initial), '--steps', '1']), contextlib.redirect_stdout(io.StringIO()):
                main()
            first = torch.load(output, weights_only=True)
            self.assertEqual(first['step'], 1)
            self.assertEqual(first['initialization']['step'], 10)
            self.assertEqual(first['context_mode'], 'no_spatial')
            with patch('sys.argv', common+['--resume', str(output), '--steps', '2']), contextlib.redirect_stdout(io.StringIO()):
                main()
            model, second = load_checkpoint(output)
            self.assertEqual(second['step'], 2)
            self.assertEqual(model.context_mode, 'no_spatial')
            self.assertLessEqual(second['best_loss'], first['best_loss'])
            self.assertEqual(second['initialization'], first['initialization'])
            for state in second['optimizer']['state'].values():
                self.assertEqual(int(state['step']), 2)


if __name__ == '__main__':
    unittest.main()
