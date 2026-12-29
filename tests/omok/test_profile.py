"""No external trace data is required for these profiler regression tests."""
import importlib.util
from pathlib import Path
import sys
import unittest

path = Path(__file__).resolve().parents[2] / "scripts/profiling/omok_decode.py"
spec = importlib.util.spec_from_file_location("_omok_decode_profile", path)
profile = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = profile
spec.loader.exec_module(profile)


class DecodeProfile(unittest.TestCase):
    def test_overlap_and_partial_rounds(self):
        def event(name, start, duration):
            return profile.Event(name, start, duration, 0., 0., 0.)

        begin = "_compute_seqlens_k_zos_kernel"
        end = "_store_mtp_info_kernel"
        events = [event(end, 0, 1), event(begin, 1, 10), event("parallel", 2, 3),
                  event(end, 13, 4), event(begin, 18, 9)]
        rounds = list(profile.windows(events))
        self.assertEqual(rounds, [events[1:4]])
        self.assertEqual(profile.metrics(rounds[0]), dict(span=16, busy=14, idle=2, overlap=3))

    def test_209_templates(self):
        target = ("_ZN9deep_gemm8mega_moe13mega_moe_implILj8ELj416ELj1ELj4096ELj6ELj5120ELj2304ELb1ELj1604E"
                  "u6__bf16Lb0ELb1ELb1ELb1ELb1ELb0ELb0ELb0ELb0ELb0ELb0ELb0EEEvPT8_PiNS0_6layout7WeightsEjfff"
                  "NS_6layout9SymBufferES3_f")
        draft = target.replace("Lj416E", "Lj160E").replace("Lj6E", "Lj3E")
        self.assertTrue(profile.require_209(target, False)["direct_routed_fp4"])
        self.assertEqual(profile.require_209(draft, True)["physical_experts"], 160)
        with self.assertRaisesRegex(ValueError, "physical_experts"):
            profile.require_209(target, True)
        with self.assertRaisesRegex(ValueError, "progress"):
            profile.require_209(draft.replace("1604", "1000"), True)
        w4a8 = target.replace("Lb1E" * 4, "Lb0E" * 4)
        with self.assertRaisesRegex(ValueError, "linear1_fp4.*linear2_fp4.*shared_w8a8.*direct_routed_fp4"):
            profile.require_209(w4a8, False)


if __name__ == "__main__":
    unittest.main()
