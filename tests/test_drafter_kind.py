"""find_drafter records the kind it resolved in cfg["drafter"]: build.py picks the drafting method from it, and
without it a model whose GGUF carries an MTP block is served kind "mtp" with no MTP weights (engine#3752)."""
import contextlib
import io
import json
import sys
import tempfile
import types
from pathlib import Path
import unittest
from unittest.mock import patch

STARTER = Path(__file__).resolve().parents[1] / "skills/loom-port-llm/starter"
sys.path.insert(0, str(STARTER / "draft"))
try:
    import find_drafter
except ModuleNotFoundError as e:   # needs huggingface_hub
    raise unittest.SkipTest(f"needs {e.name}")

FILE = "Qwen3.5-4B-DFlash-Q8_0.gguf"
# A DFlash header that passes find_drafter.check() for the target below.
KV = {"general.architecture": "dflash", "dflash.embedding_length": 2560, "dflash.target_layers": [1, 3, 5],
      "dflash.block_size": 16, "dflash.attention.key_length": 128, "tokenizer.ggml.mask_token_id": 248068}
TENSORS = {"blk.0.attn_q.weight": ("Q8_0", [128, 2560]), "blk.0.attn_v.weight": ("Q8_0", [128, 2560]),
           "blk.0.attn_k.weight": ("Q8_0", [128, 2560]), "blk.0.ffn_up.weight": ("Q8_0", [2560, 6912])}
# Qwen3.5-4B-MTP's shape: a NextN/MTP block whose K/V build.py sizes the pool for (cfg["mtp"]).
CFG = {"name": "Qwen3.5-4B", "hidden": 2560, "layers": 32, "vocab": 248320, "head_dim": 256, "kv_heads": 4,
       "mtp": {"layers": [32]}, "chat": {"call_format": "qwen_xml"}}


def build_choice(cfg):
    """build.py's --draft auto: the recorded kind first, else the GGUF's MTP block, else a drafter / assistant."""
    drafter = cfg.get("drafter") or {}
    return drafter.get("kind") or ("mtp" if cfg.get("mtp") else
                                  ("dflash" if drafter.get("gguf") else
                                   ("assist" if (cfg.get("assistant") or {}).get("gguf") else "none")))


class DrafterKind(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.cfg_path = self.tmp / "cfg.json"
        self.cfg_path.write_text(json.dumps(CFG))
        hub = types.ModuleType("huggingface_hub")   # what main() imports: an API client, unused with --repo REPO:FILE
        hub.HfApi = types.SimpleNamespace
        hub.hf_hub_download = lambda repo, path, *a, **k: str(self.tmp / path)
        self.enterContext(patch.dict(sys.modules, {"huggingface_hub": hub}))
        self.enterContext(patch.object(find_drafter, "header", lambda repo, path, nbytes=None: (KV, TENSORS)))
        self.enterContext(patch.object(find_drafter, "cached", lambda repo: {FILE: str(self.tmp / FILE)}))

    def run_find(self):
        with contextlib.redirect_stdout(io.StringIO()), \
                patch.object(sys, "argv", ["find_drafter.py", str(self.cfg_path), "unsloth/Qwen3.5-4B-MTP-GGUF",
                                           "--download", "--repo", f"z-lab/Qwen3.5-4B-DFlash-GGUF:{FILE}"]):
            find_drafter.main()
        return json.loads(self.cfg_path.read_text())

    def test_the_resolved_kind_and_block_travel_with_the_file(self):
        cfg = self.run_find()
        self.assertEqual(cfg["mtp"], {"layers": [32]})   # the target keeps its MTP block: the drafter is a separate file
        drafter = cfg["drafter"]
        self.assertEqual(drafter["kind"], "dflash")
        self.assertEqual(drafter["block_size"], 16)
        self.assertEqual(drafter["file"], FILE)
        self.assertEqual(drafter["repo"], "z-lab/Qwen3.5-4B-DFlash-GGUF")

    def test_build_picks_the_recorded_kind_not_the_models_mtp_block(self):
        cfg = self.run_find()
        self.assertEqual(build_choice(cfg), "dflash")
        # the defect: the same config with the kind dropped is served as MTP, which this package has no weights for
        without = dict(cfg, drafter={k: v for k, v in cfg["drafter"].items() if k != "kind"})
        self.assertEqual(build_choice(without), "mtp")

    def test_a_dflash2_drafter_is_recorded_as_the_method_build_knows(self):
        # The variant is gen_dflash.py's to read from the drafter's own header; no build.py --draft choice is "dflash2",
        # so the recorded kind must be the method ("dflash") or the package would declare a method nothing implements.
        tensors = dict(TENSORS, **{"blk.0.attn_conv_proj.weight": ("Q8_0", [16, 16])})
        with patch.object(find_drafter, "header", lambda repo, path, nbytes=None: (KV, tensors)):
            cfg = self.run_find()
        self.assertEqual(cfg["drafter"]["kind"], "dflash")


if __name__ == "__main__":
    unittest.main()
