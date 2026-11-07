"""T0.2 safety tests: atomic saves, single-writer lock, resume refusal.

Run with the repo-root .venv python:

    .venv/Scripts/python.exe -m unittest discover -s tmp-train/mvd -p "test_*.py" -v
"""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train  # noqa: E402

TRAIN_PY = Path(__file__).resolve().parent / 'train.py'


class TestAtomicSave(unittest.TestCase):
    def test_atomic_torch_save_leaves_no_tmp(self):
        import torch
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'ckpt-1.pt'
            train.atomic_torch_save({'step': 1}, p)
            self.assertTrue(p.exists(), 'target file must exist')
            self.assertFalse(Path(str(p) + '.tmp').exists(),
                             'no .tmp file may be left behind')
            blob = torch.load(p, map_location='cpu', weights_only=True)
            self.assertEqual(blob, {'step': 1})
            t = Path(d) / 'meta.json'
            train.atomic_write_text(t, '{"a": 1}')
            self.assertEqual(
                json.loads(t.read_text(encoding='utf-8')), {'a': 1})
            self.assertFalse(Path(str(t) + '.tmp').exists(),
                             'no .tmp file may be left behind')


class TestOutLock(unittest.TestCase):
    def test_second_acquire_blocked_and_release_cleans(self):
        with tempfile.TemporaryDirectory() as d:
            train.acquire_out_lock(d)
            lock = Path(d) / '.train.lock'
            self.assertTrue(lock.exists(), 'lock file must exist')
            pid = json.loads(lock.read_text(encoding='utf-8'))['pid']
            self.assertEqual(pid, __import__('os').getpid())
            with self.assertRaises(SystemExit) as cm:
                train.acquire_out_lock(d)
            self.assertIn('refusing', str(cm.exception.code))
            self.assertTrue(lock.exists(), 'live lock must be kept')
            train.release_out_lock(d)
            self.assertFalse(lock.exists(), 'release must clean up')
            train.acquire_out_lock(d)
            self.assertTrue(lock.exists(), 're-acquire must work')
            train.release_out_lock(d)
            self.assertFalse(lock.exists())

    def test_stale_lock_is_reclaimed(self):
        with tempfile.TemporaryDirectory() as d:
            lock = Path(d) / '.train.lock'
            lock.write_text(json.dumps({'pid': 2**31 - 1}),
                            encoding='utf-8')
            train.acquire_out_lock(d)
            self.assertTrue(lock.exists())
            pid = json.loads(lock.read_text(encoding='utf-8'))['pid']
            self.assertEqual(pid, __import__('os').getpid())
            train.release_out_lock(d)
            self.assertFalse(lock.exists())


class TestResumeRefusal(unittest.TestCase):
    def _write_pair(self, renders, targets):
        from PIL import Image
        import data
        renders.mkdir(parents=True, exist_ok=True)
        targets.mkdir(parents=True, exist_ok=True)
        Image.new('RGB', (64, 64), 'white').save(renders / 'ds0001-1.png')
        toks = list(data.VOCAB[:8])
        (targets / 'ds0001-1-bekern.txt').write_text(
            ' '.join(toks) + '\n', encoding='utf-8')

    def _run_train(self, renders, targets, out, extra=()):
        cmd = ([sys.executable, str(TRAIN_PY),
                '--renders', str(renders), '--targets', str(targets),
                '--pages', 'ds0001-1', '--steps', '1', '--eval-every', '1',
                '--height', '64', '--out', str(out)] + list(extra))
        return subprocess.run(cmd, capture_output=True, text=True,
                              timeout=900)

    def test_resume_changed_height_and_lr_refused(self):
        with tempfile.TemporaryDirectory() as d:
            renders = Path(d) / 'renders'
            targets = Path(d) / 'targets'
            out = Path(d) / 'run'
            self._write_pair(renders, targets)
            first = self._run_train(renders, targets, out)
            self.assertEqual(first.returncode, 0, first.stderr[-3000:])
            self.assertTrue((out / 'meta.json').exists())
            for flag, val, key in (('--height', '96', "'height'"),
                                   ('--lr', '1e-5', "'lr'")):
                with self.subTest(change=key):
                    r = self._run_train(renders, targets, out,
                                        ['--resume', flag, val])
                    self.assertNotEqual(r.returncode, 0,
                                        'resume with changed %s must fail'
                                        % key)
                    combined = (r.stdout or '') + (r.stderr or '')
                    self.assertIn('refusing --resume: config mismatch',
                                  combined)
                    self.assertIn(key, combined)


class TestGroundingProbe(unittest.TestCase):
    def test_grounding_probe_returns_metrics(self):
        import torch
        import data
        import model
        net = model.MvdNet(vocab=len(data.VOCAB) + 3, d_model=64,
                           layers=1, heads=4, dim_ff=128)
        net.eval()
        eimgs = torch.randn(1, 3, 128, 256)
        ref_ids = list(range(min(8, len(data.VOCAB))))
        out = train.grounding_probe(net, eimgs, ref_ids)
        self.assertIsInstance(out, tuple)
        self.assertEqual(len(out), 4)
        hyp_real, ter_real, ter_blank, blank_diff = out
        self.assertIsInstance(hyp_real, list)
        for v in (ter_real, ter_blank, blank_diff):
            self.assertIsInstance(v, float)


if __name__ == '__main__':
    unittest.main()
