"""Checks for the three component-ablation inference routes."""
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/scripts"))
import release_predict

VARIANTS = ("NO_CROSS_VIEW_MEAN_CONSISTENCY", "NO_MEAN_CONSISTENCY_SOFTMAX_AVERAGE", "NO_BRANCH_MEAN_DISAGREEMENT")

class ReadoutAblationTests(unittest.TestCase):
    def test_specs_and_checkpoint_metadata(self):
        for variant in VARIANTS:
            spec = release_predict.model_spec("ablation", "B0", variant)
            self.assertEqual(spec["artifact_id"], "ablation/B0__" + variant)
            release_predict.validate_checkpoint_metadata({"backbone": "B0", "model": {}}, spec)
    def test_softmax_probability_average(self):
        import torch
        import release_models
        a = torch.tensor([[1., -2., 3., 4., -10.]], dtype=torch.float32)
        b = torch.tensor([[-1., 2., 2., -3., 20.]], dtype=torch.float32)
        expected = (torch.softmax(a.double(), -1) + torch.softmax(b.double(), -1)) / 2
        actual = release_models.softmax_average_logp(a, b).exp()
        self.assertTrue(torch.allclose(actual, expected, atol=1e-14, rtol=1e-14))
    def test_disagreement_term_disabled(self):
        import release_models
        model = release_models.build_model("ablation", "B0", variant=VARIANTS[2])
        self.assertEqual(model.inner.base.fusion.beta, 0.0)

if __name__ == "__main__":
    unittest.main()
