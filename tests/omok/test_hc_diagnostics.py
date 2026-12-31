"""Host checks for the mHC readback, including faults hidden by a scalar NaN."""
import contextlib
import io
from pathlib import Path
import unittest
import importlib.util

import torch

spec = importlib.util.spec_from_file_location("hc_diagnostics", Path(__file__).with_name("hc_diagnostics.py"))
hc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hc)


class HCDiagnostics(unittest.TestCase):
    def test_native_pairs(self):
        # Track all five dynamic inputs independently, including the shifted pre mix.
        calls = []
        links = {"x": "y_bf16", "residual": "new_residual", "post_mix": "new_post_mix",
                 "comb_res_mix": "new_comb_res_mix", "shifted_prev_mix": "new_prev_mix"}

        def step(inputs):
            if calls:
                for name, output in links.items():
                    self.assertEqual(inputs[name], (len(calls), output))
            calls.append(inputs["weights"])
            return {k: (len(calls), k) for k in links.values()}

        a, b = {"weights": "a"}, {"weights": "b"}
        pairs = list(hc.native_pairs(a, b, step, (8, 4)))
        self.assertEqual([n for n, _, _ in pairs], [2, 4, 8])
        self.assertEqual(calls, ["a", "b"] * 4)
        self.assertEqual((a, b), ({"weights": "a"}, {"weights": "b"}))
        for depth, left, right in pairs:
            self.assertEqual(left["y_bf16"][0], depth - 1)
            self.assertEqual(right["y_bf16"][0], depth)
        calls.clear()
        self.assertEqual([n for n, _, _ in hc.native_pairs(a, b, step)], [2])
        self.assertEqual(calls, ["a", "b"])

    def test_refuse_unexpected_extra_depth(self):
        for n in (0, 1, 2, 3, 4.0, 5, 6, 7, 9, 40):
            with self.assertRaisesRegex(ValueError, "4 or 8"):
                list(hc.native_pairs({}, {}, self.fail, (n,)))

    def test_layout(self):
        # Independent scatter by producer tile, not by the consumer reshape.
        for rows in (1, 63, 64, 65, 80, 96, 160, 192, 240, 288, 384):
            pitch = (rows + 63) // 64 * 64
            scratch = torch.full((pitch*1024,), 0xff, dtype=torch.uint8)
            raw = scratch.view(torch.float32)
            t = torch.arange(rows).view(-1, 1)
            split = torch.arange(8).view(1, -1)
            x = (t*8 + split).float()
            hc_row = (t//64*8+split)*64+t%64
            rms_row = (t//16*8+split)*16+t%16
            raw[48*pitch + 24*hc_row + 23] = x
            raw[(48+192)*pitch + hc_row] = x + 1
            raw[(48+192+8)*pitch + rms_row] = x + 2
            out = hc.read_scratch(scratch, rows)
            self.assertTrue(torch.equal(out["prenorm"][:, :, 23], x))
            self.assertTrue(torch.equal(out["hc_sqr_sum"][:, :, 0], x+1))
            self.assertTrue(torch.equal(out["rms_sqr_sum"][:, :, 0], x+2))
            raw.zero_()
            self.assertTrue(torch.equal(out["rms_sqr_sum"][:, :, 0], x+2))

    def test_norm_and_first_bad_index(self):
        a = torch.full((64,), 1e30, dtype=torch.bfloat16)
        self.assertEqual(hc.relative_l2(a, a), 0)
        self.assertEqual(hc.relative_l2(a, a*2), 0.5)
        self.assertEqual(hc.relative_l2(a*0, a*0), 0)
        self.assertEqual(hc.relative_l2(a, a*0), float("inf"))
        value = torch.ones(4, 4, 5, dtype=torch.bfloat16)
        value[1, 2, 3] = float("inf")
        value[2, 1, 2] = float("nan")
        self.assertIn("residual nonfinite=2/80 first=(1, 2, 3)", hc.nonfinite("residual", value))

    def test_finite_rms_outliers_before_square_overflow(self):
        # HC96 first normalization: all six mix owners saw the same local BF16 element.
        expected = torch.ones((96, 5120), dtype=torch.bfloat16)
        got = expected.clone()
        for aiv in range(6):
            row, col = (aiv // 4) * 16 + 1, (aiv % 4) * 1280 + 240
            got[row, col] = 1.e24
            self.assertEqual(((row % 16) * 1280 + col % 1280) * got.element_size(), 3040)
        self.assertIsNone(hc.nonfinite("x", got))
        self.assertEqual(int(torch.isinf(got.float().square()).sum()), 6)
        with contextlib.redirect_stdout(io.StringIO()):
            errors = hc.compare("norm", {"x": got}, {"x": expected})
        self.assertEqual(len(errors), 1)
        self.assertIn("worst=(1, 240)", errors[0])
        self.assertIn("expected=1.0 bits=0x3f80", errors[0])

    def emulate(self, *, corrupt=None):
        rows, width = 17, 16
        pitch = 64
        seed = torch.arange(rows*width).reshape(rows, width).bfloat16()
        left = dict(new_prev_mix=torch.full((rows, 4, 1), .25),
                    new_post_mix=torch.full((rows, 4, 1), .125),
                    new_comb_res_mix=torch.eye(4).repeat(rows, 1, 1))
        right = {k: v*2 for k, v in left.items()}
        right.update(new_residual=seed[:, None, :].repeat(1, 4, 1), y_bf16=seed)
        final = hc.final_outputs(right)
        expected = hc.snapshot(final)
        if corrupt == "reference":
            final["x"][1, 2] = float("nan")
        calls = []

        def launch(residual, x, scratch, fused):
            raw = scratch.view(torch.float32)
            calls.append((fused, scratch.data_ptr(), int(scratch[0])))
            for k, offset in zip(hc.MIXES, (0, 4, 8)):
                for value, bank in ((right[k], 0), (left[k], 24)):
                    if bank and not fused and k == "new_post_mix":
                        value = torch.zeros_like(value)
                    first = (offset+bank)*pitch
                    raw[first:first+value.numel()].copy_(value.reshape(-1))
            # Use finite numbers in live work fields. Inactive coefficient slots retain 0xff.
            raw[48*pitch:].fill_(1.)
            residual.copy_(expected["residual"])
            x.copy_(expected["x"])
            if corrupt == "poison" and fused and calls[-1][2] == 255:
                raw[24*pitch + 5] = float("nan")
                raw[48*pitch + (4*64+6)*24 + 7] = float("nan")
                residual[9, 3, 2] = float("nan")
            if corrupt == "guard":
                scratch.as_strided((1,), (1,), storage_offset=0).zero_()

        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            hc.run_cases(launch, seed, pitch*1024, left, right, final, diagnostic=True)
        return calls, log.getvalue()

    def test_both_variants_and_replay(self):
        calls, log = self.emulate()
        self.assertEqual(len(calls), 6)
        self.assertEqual(len(set(address for _, address, _ in calls)), 1)
        self.assertEqual([int(v) for _, _, v in calls[:2]], [255, 0])
        self.assertEqual(log.count("changed_vs_ff=none"), 4)

    def test_distinguish_producer_and_reference(self):
        with self.assertRaises(AssertionError) as failure:
            self.emulate(corrupt="poison")
        text = str(failure.exception)
        self.assertIn("fused=True scratch=ff.previous.new_prev_mix", text)
        self.assertIn("first=(6, 4, 7)", text)
        self.assertIn("scratch=ff.residual", text)
        self.assertNotIn("scratch=00", text)
        self.assertNotIn("fused=False", text)
        with self.assertRaisesRegex(AssertionError, "reference.final.x nonfinite=1"):
            self.emulate(corrupt="reference")
        with self.assertRaisesRegex(AssertionError, "overwrote before scratch"):
            self.emulate(corrupt="guard")


if __name__ == "__main__":
    unittest.main()
