"""The sampling gate compares like with like: llama.cpp's side is renormalised to the engine's cap."""
import importlib.util
from pathlib import Path
import sys
import types
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "skills/loom-benchmark/scripts/sampling_check.py"


def load():
    sys.path.insert(0, str(SCRIPT.parent))   # bench_common lives beside it
    # The packaging CI job installs no third-party modules. These arms only exercise renorm_to_cap,
    # so the request and the kit-model imports sampling_check.py also makes are stubbed out.
    if "requests" not in sys.modules:
        try:
            import requests  # noqa: F401
        except ImportError:
            sys.modules["requests"] = types.ModuleType("requests")
    bench = types.ModuleType("bench_common")   # its import chain pulls in jinja2 via the kit's chat_probe
    bench.Package = bench.llama_greedy = None
    sys.modules["bench_common"] = bench
    spec = importlib.util.spec_from_file_location("sampling_check", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class RenormToCapTests(unittest.TestCase):
    def setUp(self):
        self.mod = load()

    def test_mass_is_renormalised_and_the_drop_is_reported(self):
        got, dropped = self.mod.renorm_to_cap({1: 0.5, 2: 0.3, 3: 0.1, 4: 0.1}, cap=2)
        self.assertEqual(list(got), [1, 2])
        self.assertAlmostEqual(sum(got.values()), 1.0)
        self.assertAlmostEqual(got[1], 0.625)
        self.assertAlmostEqual(dropped, 0.2)

    def test_a_short_list_is_left_alone(self):
        got, dropped = self.mod.renorm_to_cap({1: 0.6, 2: 0.4}, cap=64)
        self.assertEqual(got, {1: 0.6, 2: 0.4})
        self.assertEqual(dropped, 0.0)

    def test_the_default_cap_is_the_engines_sixty_four(self):
        self.assertEqual(self.mod.ENGINE_TOP_K_CAP, 64)
        probs = {i: 1.0 for i in range(100)}
        got, dropped = self.mod.renorm_to_cap(probs)
        self.assertEqual(len(got), 64)
        self.assertAlmostEqual(dropped, 36.0)

    def test_a_heavy_tail_is_not_silently_absorbed(self):
        probs = {i: 0.0125 for i in range(80)}   # a distribution that sums to 1 with a fat tail
        got, dropped = self.mod.renorm_to_cap(probs)
        self.assertAlmostEqual(sum(got.values()), 1.0)
        self.assertGreater(dropped, 0.0)


    def test_the_gate_actually_uses_it(self):
        src = SCRIPT.read_text(encoding="utf-8")
        self.assertIn("probs, dropped = renorm_to_cap(raw)", src)
        self.assertNotIn("n_probs=20", src)   # asks llama.cpp for the cap + 1, not for 20


if __name__ == "__main__":
    unittest.main()
