"""SDK 0.3 removed --parameter_mode=preload: a new card's Quick start never emits it (the default file-backed loader is the
0.3 path), while a 0.2 card's recorded serve_args still render as recorded."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
CARD = os.path.join(ROOT, "skills", "loom-benchmark", "scripts", "card")
sys.path.insert(0, CARD)
sys.path.insert(0, os.path.join(ROOT, "skills", "loom-kb"))
import card_lib  # noqa: E402

FLINT = os.path.join(CARD, "test", "flint")
PRE = "--parameter_mode=preload"


class NoAutoPreload(unittest.TestCase):
    def test_card_serve_args_is_the_registry_flags(self):
        for g in card_lib.GPUS:
            for weights in (None, 1, 40_000_000_000, 200_000_000_000):
                self.assertEqual(card_lib.card_serve_args(g, weights), card_lib.gpu_serve_args(g), (g, weights))
                self.assertNotIn(PRE, card_lib.card_serve_args(g, weights))

    def test_data_file_serve_args_win(self):
        info = {"devices": {"gfx1150": {"serve_args": ["--memory_bytes=1"]}}}
        self.assertEqual(card_lib.info_serve_args(info, "gfx1150", 1), ["--memory_bytes=1"])

    def test_recorded_02_quick_start_keeps_its_preload(self):
        info = {"devices": {"strix-halo": {"serve_args": ["--pool_backing=fixed", PRE]}}}
        self.assertEqual(card_lib.info_serve_args(info, "strix-halo", 1), ["--pool_backing=fixed", PRE])

    def test_weight_bytes_sums_every_parameter_file_once(self):
        pf = card_lib.load_package(os.path.join(FLINT, "pkg"))
        self.assertEqual(card_lib.package_weight_bytes(pf["model"], pf["lock"]), 23387911136 + 239808192)   # not the tokenizer
        self.assertIsNone(card_lib.package_weight_bytes(pf["model"], {}))


class Render(unittest.TestCase):
    def render(self, weights):
        with tempfile.TemporaryDirectory() as w:
            shutil.copytree(os.path.join(FLINT, "pkg"), w, dirs_exist_ok=True)
            info = json.load(open(os.path.join(FLINT, "expected", "info.json")))
            for d in info["devices"].values():
                d.pop("quick_start", None)   # a card of these weights: make_info.py build would record the Quick start from them
            json.dump(info, open(os.path.join(w, "info.json"), "w"))
            lock = json.load(open(os.path.join(w, "model.json.lock")))
            lock["files"][0]["size"] = weights
            json.dump(lock, open(os.path.join(w, "model.json.lock"), "w"))
            subprocess.run([sys.executable, "-I", os.path.join(CARD, "render_card.py"), w], check=True, capture_output=True)
            return open(os.path.join(w, "README.md"), encoding="utf-8").read()

    def test_new_card_does_not_preload(self):
        for weights in (30_000_000_000, 70_000_000_000):
            md = self.render(weights)
            self.assertNotIn(PRE, md)
            self.assertNotIn("stock host", md)


if __name__ == "__main__":
    unittest.main()
