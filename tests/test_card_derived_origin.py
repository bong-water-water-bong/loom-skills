"""A starter build's package names its weights by local path (no model.json @origin): the card still gets the Quick
start record a card schema requires, from the GGUF llm_config.json records (engine#3751), and names the checkpoint as
unknown rather than inventing a repo."""
import json
import shutil
import sys
import tempfile
from pathlib import Path
import unittest

CARD = Path(__file__).resolve().parents[1] / "skills/loom-benchmark/scripts/card"
sys.path.insert(0, str(CARD))
try:
    import card_lib
    import make_info
    import render_card
except ModuleNotFoundError as e:   # the card scripts need requests / gguf: not installed in the unit-test job
    raise unittest.SkipTest(f"needs {e.name}")

SLUG = "unsloth-Qwen3-0.6B-loom"
REPO = f"loom-fun/{SLUG}"


def strip_origin(pkg):
    """model.json as the starter's build.py writes it: parameter files carry a local path, and there is no origins block."""
    path = pkg / "model.json"
    model = json.loads(path.read_text())
    model.pop("origins", None)
    for variant in model["variants"].values():
        for service in variant["services"].values():
            for param in (service.get("parameters") or {}).values():
                for f in param.get("files", []):
                    f.pop("origin", None)
    path.write_text(json.dumps(model, indent=1))


class DerivedOriginCard(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.pkg = self.tmp / "pkg"
        shutil.copytree(CARD / "test/r9700/pkg", self.pkg)
        strip_origin(self.pkg)

    def build(self):
        make_info.main(["build", str(self.pkg), "--repo", REPO, "--upstream", "none",
                        "--generator-commit", "0" * 40, "--gpus", "strix-halo", "--device-results", "none"])
        return json.loads((self.pkg / "info.json").read_text())

    def test_quick_start_is_written_without_a_checkpoint_origin(self):
        quick = self.build()["devices"]["strix-halo"]["quick_start"]
        self.assertEqual(set(quick), {"preset", "device", "args"})   # info_schema.json's required keys
        self.assertEqual(quick["preset"], "chat")

    def test_the_derived_checkpoint_names_the_file_and_invents_no_repo(self):
        facts = card_lib.package_facts(card_lib.load_package(self.pkg))
        ckpt = facts["checkpoint"]
        self.assertTrue(ckpt["derived"])
        self.assertIsNone(ckpt["repo"])   # build.py records no origin: the local path is not one
        self.assertIsNone(ckpt["revision"])
        self.assertEqual(ckpt["file"], "Qwen3-0.6B-Q4_K_M.gguf")
        self.assertEqual(facts["name"], "Qwen3-0.6B-Q4_K_M")

    def test_a_recorded_origin_still_wins(self):
        shutil.copy(CARD / "test/r9700/pkg/model.json", self.pkg / "model.json")
        ckpt = card_lib.package_facts(card_lib.load_package(self.pkg))["checkpoint"]
        self.assertEqual(ckpt["repo"], "unsloth/Qwen3-0.6B-GGUF")
        self.assertEqual(ckpt["revision"], "50968a4468ef4233ed78cd7c3de230dd1d61a56b")
        self.assertNotIn("derived", ckpt)

    def test_the_card_names_no_base_model_it_does_not_know(self):
        self.build()
        readme = render_card.render(str(self.pkg))
        self.assertNotIn("base_model: None", readme)
        self.assertNotIn("huggingface.co/None", readme)
        self.assertIn("the package records no checkpoint origin", readme)
        self.assertIn("the package records no checkpoint origin", render_card.render_report(str(self.pkg)))

    def test_a_package_that_names_no_checkpoint_at_all_is_still_refused(self):
        path = self.pkg / "llm_config.json"
        cfg = json.loads(path.read_text())
        cfg.pop("gguf", None)
        path.write_text(json.dumps(cfg))
        model_path = self.pkg / "model.json"
        model = json.loads(model_path.read_text())
        for service in next(iter(model["variants"].values()))["services"].values():
            service["parameters"] = {}
        model_path.write_text(json.dumps(model))
        with self.assertRaises(SystemExit) as e:
            card_lib.package_facts(card_lib.load_package(self.pkg))
        self.assertIn("does not say which checkpoint", str(e.exception))


if __name__ == "__main__":
    unittest.main()
