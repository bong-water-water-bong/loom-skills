"""ktest_more.moe_combine_case lays its launch out in the order the kernel's own launch ABI declares.

engine#3748: the case was written for gen_moe.combine's plain arity (tokens, ys, wts, y), but a package with a shared
gate launches the shared_gated variant (tokens, ys, wts, sg, y), so the generated check file failed to compile:
`error [STRUCTURE/013]: 'argument' has 4 values but 'kernel ABI argument' has 5`. The case now reads the ABI off the
kernel text, so both shapes follow the kernel that the package actually generated.
"""
import importlib.util
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STARTER = ROOT / "skills" / "loom-port-llm" / "starter"
sys.path.insert(0, str(STARTER))

HAVE = all(importlib.util.find_spec(m) for m in ("numpy",))

if HAVE:
    import numpy as np
    import gen_moe as GM
    import ktest_more


def launch_args(case_text):
    """The argument list of the case's kernel.launch, split at top level."""
    line = next(l for l in case_text.splitlines() if "kernel.launch" in l)
    args = re.search(r"kernel\.launch @\w+(\[[^\]]*\])?\((.*?)\)\s*:", line).group(2)
    depth, out, cur = 0, [], ""
    for ch in args:
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
        else:
            cur += ch
    return out + [cur.strip()]


def make_case(kernel_text):
    files = {}
    case = ktest_more.moe_combine_case(lambda name, a: files.__setitem__(name, a), np.random.default_rng(19), kernel_text)
    return case, files


@unittest.skipUnless(HAVE, "needs numpy")
class MoeCombineArity(unittest.TestCase):
    def test_plain_combine_launches_four_arguments(self):
        k = GM.combine(2048, 8)
        case, files = make_case(k)
        self.assertEqual([n for n, _ in ktest_more._launch_abi(k)], ["tokens_arg", "ys", "wts", "y"])
        self.assertEqual(len(launch_args(case)), 4)
        self.assertNotIn("moe_combine_sg", files)

    def test_shared_gated_combine_launches_five_arguments(self):
        k = GM.shared_gated(GM.combine(2048, 8, acc=True))
        case, files = make_case(k)
        self.assertEqual([n for n, _ in ktest_more._launch_abi(k)], ["tokens_arg", "ys", "wts", "sg", "y"])
        self.assertEqual(len(launch_args(case)), 5)
        self.assertIn("%sg", launch_args(case))
        # The gate is tested, not just passed: the reference scales the accumulated y by sg.
        ys, wts, sg, y0, expect = (files["moe_combine_" + n].astype(np.float64)
                                   for n in ("ys", "wts", "sg", "y", "y_e"))
        np.testing.assert_allclose(expect, (wts[..., None] * ys).sum(1) + sg[:, None] * y0, rtol=1e-5, atol=1e-5)

    def test_unknown_abi_is_reported_rather_than_launched(self):
        k = GM.combine(2048, 8).replace("%wts: buffer, %y: buffer) {", "%wts: buffer, %extra: buffer, %y: buffer) {")
        self.assertIsNone(make_case(k)[0])


if __name__ == "__main__":
    unittest.main()
