import tempfile
import unittest
from pathlib import Path

from evaluation import metrics, split_samples, tune


class EvaluationTests(unittest.TestCase):
    def test_duplicate_and_conflict(self):
        with tempfile.TemporaryDirectory() as directory:
            samples = []
            for i in range(40):
                path = Path(directory) / str(i)
                path.write_text(str(i))
                samples.append((path, i % 2))
            samples.extend([(samples[0][0], 0), (samples[1][0], 0)])
            train, val, test = split_samples(samples)
            ids = train + val + test
            self.assertEqual(len(ids), 39)
            self.assertEqual(set(ids), set(range(40)) - {1})
            self.assertEqual((train, val, test), split_samples(samples))

    def test_tune_and_tie(self):
        self.assertEqual(tune([0, 1], [0.1, 0.9], 0.35), 0.35)
        self.assertEqual(tune([0, 1], [0.25, 0.3], 0.35), 0.3)

    def test_counts(self):
        result = metrics([1, 0, 1, 0], [0.5, 0.9, 0, 0], 0.5)
        self.assertEqual(result, dict(accuracy=0.5, precision=0.5, recall=0.5,
                                      f1=0.5, tp=1, tn=1, fp=1, fn=1))
        self.assertEqual(metrics([1], [0], 0.5)["f1"], 0)
