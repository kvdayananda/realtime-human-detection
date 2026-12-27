import unittest
from unittest.mock import Mock

import numpy as np

from accuracy_boost import blend, choice, fit_heads, head_prob, score_detector


class AccuracyBoostTests(unittest.TestCase):
    def test_blend_endpoints(self):
        self.assertEqual(blend([0.2, 0.5], [0.8, 0.1], 0), [0.2, 0.5])
        self.assertEqual(blend([0.2, 0.5], [0.8, 0.1], 1), [0.8, 0.1])
        np.testing.assert_allclose(blend([0.2, 0.5], [0.8, 0.1], 0.5), [0.5, 0.3])
        with self.assertRaises(ValueError):
            blend([], [0.1], 0.5)
        with self.assertRaises(ValueError):
            blend([0.2], [0.8], 1.5)

    def test_choice_uses_accuracy_and_prefers_first_in_tie(self):
        labels = [0, 1, 0, 1]
        name, threshold, result = choice(labels, [
            ("worse", [0.9, 0.2, 0.2, 0.9]),
            ("simpler", [0.1, 0.7, 0.2, 0.8]),
            ("complex", [0.01, 0.99, 0.1, 0.99]),
        ])
        self.assertEqual(name, "simpler")
        self.assertEqual(threshold, 0.35)
        self.assertEqual(result["accuracy"], 1.0)

    def test_exported_head_matches_validation_probabilities(self):
        x = np.array([[-2.0, 1], [-1.0, 1], [1.0, 1], [2.0, 1]])
        val = np.array([[-1.2, 1], [1.2, 1]])
        for _, coef, intercept, predictions in fit_heads(x, [0, 0, 1, 1], val):
            np.testing.assert_allclose(head_prob(val, coef, intercept), predictions, atol=1e-12)
            self.assertLess(predictions[0], predictions[1])

    def test_no_boxes_returns_zero(self):
        model = Mock()
        model.predict.side_effect = [
            [Mock(boxes=None)],
            [Mock(boxes=Mock(conf=Mock(tolist=Mock(return_value=[0.2, 0.8]))))],
        ]
        scores, _ = score_detector(model, ["first.png", "second.png"], 960)
        self.assertEqual(scores, [0, 0.8])
        self.assertEqual(model.predict.call_args.kwargs["imgsz"], 960)
        self.assertEqual(model.predict.call_args.kwargs["classes"], [0])


if __name__ == "__main__":
    unittest.main()
