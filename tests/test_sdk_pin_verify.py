"""The sdk block a package declares must match the SDK that built it (engine#3749).

The kit used to write a constant pin into every package regardless of the environment, which is how 28 published
cards came to declare hrx-loom 0.2.0 while the venv that built them held 0.3.0.
"""
import importlib.util
import os
import re
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.join(HERE, "..", "skills", "loom-port-llm", "starter", "kit_source.py")


def load():
    spec = importlib.util.spec_from_file_location("kit_source_under_test", KIT)
    assert spec is not None and spec.loader is not None, KIT
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class SdkPin(unittest.TestCase):
    def setUp(self):
        self.ks = load()

    def test_a_matching_environment_returns_the_record(self):
        rec = {"hrx_loom": self.ks.SDK_PIN["hrx_loom"], "source": "pypi"}
        self.assertEqual(self.ks.verify_sdk(rec), rec)

    def test_a_mismatched_environment_refuses_instead_of_stamping_the_pin(self):
        with self.assertRaises(SystemExit) as cm:
            self.ks.verify_sdk({"hrx_loom": "0.0.0-not-the-pin"})
        msg = str(cm.exception)
        self.assertIn("0.0.0-not-the-pin", msg)          # names what is installed
        self.assertIn(self.ks.SDK_PIN["hrx_loom"], msg)  # and what the programs need

    def test_an_unreadable_environment_warns_and_does_not_raise(self):
        self.assertIsNone(self.ks.verify_sdk({"verified": False}))  # no hrx_loom key

    def test_the_pin_carries_what_the_schema_needs(self):
        pin = self.ks.SDK_PIN
        for k in ("hrx_loom", "source", "wheel_sha256", "hrx_system_sha"):
            self.assertTrue(pin.get(k), f"SDK_PIN needs {k}")
        self.assertRegex(pin["wheel_sha256"], r"^[0-9a-f]{64}$")
        self.assertRegex(pin["hrx_system_sha"], r"^[0-9a-f]{40}$")
        self.assertNotEqual(pin["hrx_loom"], "0.2.0", "the stale pin is the defect (engine#3749)")

    def test_build_verifies_before_it_writes_the_block(self):
        with open(os.path.join(os.path.dirname(KIT), "build.py"), encoding="utf-8") as f:
            build = f.read()
        i = build.index("verify_sdk(")
        j = build.index('bench["sdk"] = dict(SDK_PIN)')
        self.assertLess(i, j, "verify_sdk must run before the sdk block is written")


if __name__ == "__main__":
    unittest.main()
