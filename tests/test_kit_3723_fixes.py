"""Kit fixes for #3723 W1/W2/W5: a chat-only block's tool-call history renders as control.loom's default (XML), and a
normalizer "Prepend" dummy prefix is dropped for replies while kept for prompts that open with a special token."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STARTER = ROOT / "skills/loom-port-llm/starter"
BENCH = ROOT / "skills/loom-benchmark/scripts"


class ChatOnlyToolHistory(unittest.TestCase):
    def test_call_format_none_renders_tool_calls_as_control_loom_default_xml(self):
        sys.path.insert(0, str(STARTER))
        try:
            import chat_probe as cp
        except ModuleNotFoundError as e:
            raise unittest.SkipTest(f"chat_probe needs {e.name}")
        chat = {"call_format": "none"}
        call = {"name": "get_weather", "arguments": json.dumps({"city": "Zürich", "n": 2}, ensure_ascii=False)}
        self.assertEqual(cp.render_call(chat, call),
                         '<tool_call>\n<function=get_weather>\n<parameter=city>\nZürich\n</parameter>\n'
                         '<parameter=n>\n2\n</parameter>\n</function>\n</tool_call>')


class PrependDummyPrefix(unittest.TestCase):
    def setUp(self):
        try:
            from tokenizers import Tokenizer
        except ModuleNotFoundError as e:
            raise unittest.SkipTest(f"needs tokenizers: {e.name}")
        sys.path.insert(0, str(BENCH))
        from bench_common import no_dummy_prefix
        self.no_dummy_prefix = no_dummy_prefix
        spec = {
            "version": "1.0", "truncation": None, "padding": None,
            "added_tokens": [{"id": 0, "content": "<s>", "single_word": False, "lstrip": False, "rstrip": False,
                              "normalized": False, "special": True}],
            "normalizer": {"type": "Sequence", "normalizers": [
                {"type": "Prepend", "prepend": "▁"},
                {"type": "Replace", "pattern": {"String": " "}, "content": "▁"}]},
            "pre_tokenizer": None, "post_processor": None, "decoder": None,
            "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None,
                      "end_of_word_suffix": None, "fuse_unk": False,
                      "vocab": {"<s>": 0, "▁": 1, "▁A": 2, "A": 3, "▁B": 4, "B": 5}, "merges": []},
        }
        self.tok = Tokenizer.from_str(json.dumps(spec))

    def test_reply_has_no_dummy_prefix(self):
        self.assertEqual(self.tok.encode("A").ids, [1, 3])   # "▁" + "A" (the dummy prefix)
        self.assertEqual(self.no_dummy_prefix(self.tok).encode("A").ids, [3])

    def test_special_token_prompt_keeps_server_tokenization(self):
        raw = self.tok.encode("<s>A").ids
        self.assertEqual(self.no_dummy_prefix(self.tok).encode("<s>A").ids, raw)
        self.assertEqual(raw, [0, 1, 3])   # server keeps the "▁" after the leading special token



class Gemma3PostNormEps(unittest.TestCase):
    """inspect_gguf.py gives Gemma 3 post_attention_norm/post_ffw_norm the model RMS eps, not gen_llm's 1e-8 default."""

    def test_inspector_sets_gemma3_post_norm_eps_to_rms_eps(self):
        import os
        import subprocess
        import tempfile

        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "model.gguf").write_bytes(b"gguf")
            # Minimal GGUF reader stub so this runs in the unit-test job (no gguf wheel).
            (d / "gguf.py").write_text("""
class _V:
    def __init__(self, v): self.v = v
    def contents(self): return self.v
class _TT:
    def __init__(self, name): self.name = name
class _T:
    def __init__(self, name, shape):
        self.name = name; self.shape = shape; self.tensor_type = _TT("q8_0")
class GGUFReader:
    def __init__(self, path):
        self.fields = {
            "general.architecture": _V("gemma3"),
            "gemma3.context_length": _V(128),
            "gemma3.embedding_length": _V(256),
            "gemma3.block_count": _V(2),
            "gemma3.feed_forward_length": _V(512),
            "gemma3.attention.head_count": _V(2),
            "gemma3.attention.head_count_kv": _V(1),
            "gemma3.attention.key_length": _V(128),
            "gemma3.attention.layer_norm_rms_epsilon": _V(1e-6),
            "gemma3.rope.freq_base": _V(10000.0),
            "tokenizer.ggml.eos_token_id": _V(1),
            "tokenizer.ggml.tokens": _V(["<eos>", "<end_of_turn>"]),
        }
        self.tensors = [
            _T("token_embd.weight", [256, 32]),
            _T("blk.0.post_attention_norm.weight", [256]),
            _T("blk.0.post_ffw_norm.weight", [256]),
        ]
""")
            env = dict(os.environ, PYTHONPATH=str(d))
            r = subprocess.run([sys.executable, str(STARTER / "inspect_gguf.py"), str(d / "model.gguf"),
                                str(d / "out.json")], env=env, capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            cfg = json.loads((d / "out.json").read_text())
            self.assertEqual(cfg["post_norms"], True)
            self.assertEqual(cfg["post_norm_eps"], cfg["rms_eps"])
            self.assertEqual(cfg["post_norm_eps"], 1e-6)


class RopeKeysNeverTakenFromReference(unittest.TestCase):
    """find_reference.py OWN: RoPE keys are the checkpoint's own (engine#3723 W2c: a rope key the GGUF lacked was copied
    from a Llama-3.2 reference into the MiniCPM-V-4 cfg)."""

    def test_rope_keys_are_own_and_never_taken(self):
        import argparse
        import tempfile
        from unittest import mock

        sys.path.insert(0, str(ROOT / "skills/loom-port-llm"))
        import find_reference as fr

        self.assertTrue(fr.ROPE_KEYS <= fr.OWN, fr.ROPE_KEYS - fr.OWN)
        self.assertTrue(fr.ROPE_KEYS <= fr.EXCLUDE, fr.ROPE_KEYS - fr.EXCLUDE)

        ref = {"target": {"arch": "llama"},
               "ranked": [{"repo": "org/ref", "sha": "abc123", "arch": "llama", "score": 1, "reasons": [],
                           "generator": "g", "kit_example": None}]}
        cfg = {"arch": "llama", "name": "m", "rope_theta": 10000.0}
        rc = {"arch": "llama", "name": "refname", "rope_freq_factors": [1.0, 32.0],
              "rope_scaling": {"type": "longrope"}, "rope_type": "norm", "related_key": "taken"}
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "ref.json").write_text(json.dumps(ref))
            (d / "cfg.json").write_text(json.dumps(cfg))
            a = argparse.Namespace(reference=str(d / "ref.json"), cfg=str(d / "cfg.json"), pick=None, chat_failed=True)
            with mock.patch.object(fr, "jfile", return_value=rc):
                fr.cmd_apply(a)
            out = json.loads((d / "cfg.json").read_text())
        self.assertEqual(out.get("related_key"), "taken")
        for k in ("rope_freq_factors", "rope_scaling", "rope_type"):
            self.assertNotIn(k, out)
        self.assertFalse(fr.ROPE_KEYS & set(out["reference"]["taken"]))


class OfficialLongropeFactors(unittest.TestCase):
    """inspect_gguf.py takes rope_scaling longrope/llama3 factors from the official config.json when the GGUF has no
    rope_freqs.weight tensor, and stops when longrope has short_factor != long_factor (engine#3723 W2c)."""

    STUB = """
class _V:
    def __init__(self, v): self.v = v
    def contents(self): return self.v
class _TT:
    def __init__(self, name): self.name = name
class _T:
    def __init__(self, name, shape):
        self.name = name; self.shape = shape; self.tensor_type = _TT("q8_0")
class GGUFReader:
    def __init__(self, path):
        self.fields = {
            "general.architecture": _V("llama"),
            "llama.context_length": _V(32768),
            "llama.embedding_length": _V(256),
            "llama.block_count": _V(2),
            "llama.feed_forward_length": _V(512),
            "llama.attention.head_count": _V(2),
            "llama.attention.head_count_kv": _V(1),
            "llama.attention.key_length": _V(128),
            "llama.attention.layer_norm_rms_epsilon": _V(1e-6),
            "llama.rope.freq_base": _V(10000.0),
            "tokenizer.ggml.eos_token_id": _V(1),
            "tokenizer.ggml.tokens": _V(["<eos>", "<end_of_turn>"]),
        }
        self.tensors = [_T("token_embd.weight", [256, 32])]
"""

    def _run(self, cfg_rs, config=True):
        import os
        import subprocess
        import tempfile

        factors = [round(1.0 + 0.05 * i, 4) for i in range(64)]
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "model.gguf").write_bytes(b"gguf")
            (d / "gguf.py").write_text(self.STUB)
            args = [sys.executable, str(STARTER / "inspect_gguf.py"), str(d / "model.gguf"), str(d / "out.json")]
            if config:
                rs = {"rope_type": "longrope", "factor": 1.0, "original_max_position_embeddings": 32786,
                      "short_factor": factors, "long_factor": factors}
                rs.update(cfg_rs)
                (d / "config.json").write_text(json.dumps({"rope_scaling": rs}))
                args.append(str(d / "config.json"))
            r = subprocess.run(args, env=dict(os.environ, PYTHONPATH=str(d)), capture_output=True, text=True)
            cfg = json.loads((d / "out.json").read_text()) if (d / "out.json").exists() else None
        return r, cfg, factors

    def test_longrope_factors_come_from_the_official_config(self):
        r, cfg, factors = self._run({})
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(cfg["rope_freq_factors"], factors)
        self.assertEqual(cfg["rope_freq_factors_source"]["kind"], "official_config")
        self.assertIn("longrope", cfg["rope_freq_factors_source"]["rope_scaling"])

    def test_no_config_leaves_no_factors(self):
        r, cfg, _ = self._run({}, config=False)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertNotIn("rope_freq_factors", cfg)
        self.assertIn("no rope_freqs.weight", r.stdout)

    def test_longrope_short_ne_long_stops(self):
        r, _, _ = self._run({"short_factor": [1.5] * 64})
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("short_factor != long_factor", r.stderr)


if __name__ == "__main__":
    unittest.main()
