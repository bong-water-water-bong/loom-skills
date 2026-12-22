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


if __name__ == "__main__":
    unittest.main()
