import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from accuracy_boost import load_presence_recipe, head_prob
from export_presence_models import export, RUN


class ExportTests(unittest.TestCase):
    def test_lossless_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            names = export(RUN / "presence_recipe.json", RUN / "tta_presence_recipe.json", root)
            before = json.loads((RUN / "presence_recipe.json").read_text())
            loaded = load_presence_recipe(root / names[1])
            self.assertEqual(before["coef"], loaded["coef"])
            self.assertEqual(before["intercept"], loaded["intercept"])
            features = np.random.default_rng(42).normal(size=(3, 512))
            np.testing.assert_array_equal(
                head_prob(features, before["coef"], before["intercept"]),
                head_prob(features, loaded["coef"], loaded["intercept"]))
            self.assertTrue(load_presence_recipe(root / names[2])["augment"])
            with (root / names[0]).open("ab") as f:
                f.write(b"tampered")
            with self.assertRaisesRegex(ValueError, "do not match"):
                load_presence_recipe(root / names[1])
            with self.assertRaises(FileExistsError):
                export(RUN / "presence_recipe.json", RUN / "tta_presence_recipe.json", root)


if __name__ == "__main__":
    unittest.main()
