"""CPU checks. No downloads or training data."""
import io
import tempfile
import unittest
import zipfile
from pathlib import Path

import torch
from torchmetrics.image.fid import FrechetInceptionDistance

import intervene as a
from summarize import summarize


class LinearVelocity(torch.nn.Module):
    def forward(self, z, time, labels):
        return .5 * z


class TinyFeatures(torch.nn.Module):
    num_features = 3

    def forward(self, x):
        return x.mean((2, 3))


class TestAnalysis(unittest.TestCase):
    def test_bands_and_budget(self):
        x = torch.randn(12, 3, 32, 32)
        ref = torch.randn_like(x)
        ref[0] = x[0]
        parts = a.bands(ref-x)
        torch.testing.assert_close(sum(a.ms(b) for b in parts.values()), a.ms(ref-x))
        out = dict(a.interventions(x, ref, .02))
        self.assertEqual(len(out), 10)
        for name in ("low", "mid", "high", "full"):
            plus = out[name + "_toward"]
            minus = out[name + "_away"]
            torch.testing.assert_close(plus + minus, 2*x)
            torch.testing.assert_close(plus[0], x[0])
            torch.testing.assert_close(a.ms(plus-x)[1:].sqrt(), torch.full((11,), .02))
            self.assertLess(a.ms(plus-ref).mean(), a.ms(x-ref).mean())

    def test_diagnostics_and_references(self):
        net = LinearVelocity()
        test = torch.zeros(5, 3, 32, 32, dtype=torch.uint8)
        probe = a.long_probe(net, test, 2, "cpu")
        self.assertGreater(probe["point_long_y"], 0)
        self.assertGreater(probe["point_long_v"], 0)
        self.assertGreater(probe["split_long"], 0)
        x, y = a.outputs(net, 7, 101, 3, "nfe16", 20, "cpu")
        z, w = a.outputs(net, 7, 101, 2, "ode", 20, "cpu")
        torch.testing.assert_close(x, z)
        torch.testing.assert_close(y, x * 2 * (1 - .5/16)**16)
        torch.testing.assert_close(w, x * 2 * (1 - .025 + .025**2/2)**20)

    def test_fid_resets(self):
        metric = FrechetInceptionDistance(feature=TinyFeatures(), normalize=True,
                                          reset_real_features=False)
        data = torch.rand(24, 3, 32, 32)
        metric.update(data, real=True)
        rows = list(a.evaluate(metric, data*2-1, torch.randn_like(data), .02, "cpu"))
        self.assertEqual(int(metric.fake_features_num_samples), len(data))
        self.assertEqual(int(metric.real_features_num_samples), len(data))
        self.assertEqual(rows[0]["fid_gain"], 0)
        self.assertLess(rows[0]["fid"], rows[1]["fid"])

    def test_reject_weak(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "step_006000.pt"
            torch.save({"settings": {"arm": "weak"}}, path)
            with self.assertRaises(ValueError):
                a.load_model(path, "raw", "cpu")

    def test_audit(self):
        with zipfile.ZipFile(io.BytesIO(), "w") as z:
            z.writestr("settings.json", '{"arm":"mf"}')
            z.writestr("quality.csv", "step,kind,route,n,fid\n1,raw,1,5,3\n1,raw,16,5,1\n")
            z.writestr("path.csv", "step,kind,sample,err_low,err_mid,err_high,gap16\n1,raw,1,1,2,3,6\n")
            result = summarize(z, "raw")
            self.assertEqual(result[0]["gap16"], 6)
            self.assertEqual(result[0]["fid_gap"], 2)


if __name__ == "__main__":
    unittest.main()
