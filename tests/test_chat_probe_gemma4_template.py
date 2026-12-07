"""Renderer v2: the gate's simulated chat is the model's own template render (engine#3879).

The agent gate (`agent_golden.py`) compares loom-serve's `/v1/chat/completions/input_tokens` with a
rendering of the same request. That rendering used to be `simulate()`'s model of the card's `chat`
block, and the model prints tool declarations as OpenAI JSON. Gemma 4's template prints them as
`<|tool>declaration:NAME{...}<tool|>` with `<|"|>`-quoted strings and upper-cased types, so the gate
measured a prompt the model never saw and marked a correct server wrong on every turn of both failed
runs. A kit that carries the model's own template in `chat_template.jinja` beside `chat_probe.py` now
renders with that template (`simulate_template`), with the server's thinking default.

The template fixture is byte-identical to the GGUF's `tokenizer.chat_template`
(`lmstudio-community/gemma-4-26B-A4B-it-GGUF@f6e67478`, `gemma-4-26B-A4B-it-Q4_K_M.gguf`); its
sha256 is asserted below, so a refreshed fixture cannot quietly stop being the model's.
"""
import hashlib
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "tests/data/gemma4-26b-chat-template.jinja"
CARD = ROOT / "fleet/lmstudio-community-gemma-4-26B-A4B-it-loom/llm_config.json"
sys.path.insert(0, str(ROOT / "skills/loom-port-llm/starter"))
try:
    import chat_probe as cp  # noqa: E402
except ImportError:   # the starter needs jinja2; the agent-compatibility CI job installs no third-party modules
    cp = None

GGUF_TEMPLATE_SHA256 = "6a1015c47ccfcfa67c3b772385bccee357a4d37c3cda37bd202e9047f391ab82"
SYSTEM = {"role": "system", "content": "You are a helpful assistant. Use the tools when they help."}
TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city.",
     "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}},
                    "required": ["city"]}}},
    {"type": "function", "function": {"name": "calculator", "description": "Evaluate an arithmetic expression.",
     "parameters": {"type": "object", "properties": {"expression": {"type": "string"}},
                    "required": ["expression"]}}},
]
CALL = {"id": "call_0", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}
# The system turn exactly as engine#3879 recorded it from the model's own template, thinking off.
RECORDED_SYSTEM_TURN = (
    "<|turn>system\nYou are a helpful assistant. Use the tools when they help."
    "<|tool>declaration:get_weather{description:<|\"|>Current weather for a city.<|\"|>,parameters:"
    "{properties:{city:{description:<|\"|>City name<|\"|>,type:<|\"|>STRING<|\"|>}},required:[<|\"|>city<|\"|>],"
    "type:<|\"|>OBJECT<|\"|>}}<tool|>"
    "<|tool>declaration:calculator{description:<|\"|>Evaluate an arithmetic expression.<|\"|>,parameters:"
    "{properties:{expression:{type:<|\"|>STRING<|\"|>}},required:[<|\"|>expression<|\"|>],"
    "type:<|\"|>OBJECT<|\"|>}}<tool|><turn|>\n"
)
THOUGHT_CHANNEL = "<|turn>model\n<|channel>thought\n<channel|>"


@unittest.skipUnless(cp, "needs jinja2 (the starter's chat_probe)")
class Gemma4RendererTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.template = TEMPLATE.read_text(encoding="utf-8")
        cls.chat = json.loads(CARD.read_text(encoding="utf-8"))["chat"]

    def render(self, messages, tools=None, **kw):
        return cp.simulate_template(self.template, messages, tools, gen=True, bos="<bos>", **kw)

    def test_fixture_is_the_ggufs_template(self):
        self.assertEqual(hashlib.sha256(self.template.encode()).hexdigest(), GGUF_TEMPLATE_SHA256)

    def test_thinking_off_turn_matches_the_recorded_template_render(self):
        # renderer v2 against the bytes the issue captured from the model's template
        out = self.render([SYSTEM, {"role": "user", "content": "Weather in Paris?"}], TOOLS, enable_thinking=False)
        self.assertIn(RECORDED_SYSTEM_TURN, out)
        self.assertTrue(out.endswith(THOUGHT_CHANNEL), out[-60:])

    def test_server_thinking_default_is_on(self):
        # llama.cpp and loom-serve pass enable_thinking=true unless reasoning is off; the template's own
        # `| default(false)` is not the server's default (the 133-vs-135 gap of engine#3879).
        messages = [SYSTEM, {"role": "user", "content": "Weather in Paris?"}]
        default = self.render(messages, TOOLS)
        self.assertEqual(default, self.render(messages, TOOLS, enable_thinking=True))
        self.assertNotEqual(default, self.render(messages, TOOLS, enable_thinking=False))
        self.assertIn("<|turn>system\n<|think|>\n", default)
        self.assertTrue(default.endswith("<|turn>model\n"), default[-40:])

    def test_reasoning_off_level_turns_thinking_off(self):
        messages = [SYSTEM, {"role": "user", "content": "Weather in Paris?"}]
        self.assertEqual(self.render(messages, TOOLS, reasoning_effort="none"),
                         self.render(messages, TOOLS, enable_thinking=False))

    def test_tool_call_and_tool_response_use_gemma_syntax(self):
        out = self.render([SYSTEM, {"role": "user", "content": "Weather in Paris?"},
                           {"role": "assistant", "content": "", "tool_calls": [CALL], "reasoning_content": "Look."},
                           {"role": "tool", "tool_call_id": "call_0", "content": "18 C"},
                           {"role": "user", "content": "Thanks"}], TOOLS)
        self.assertIn("<|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>}<tool_call|>", out)
        self.assertIn("<|tool_response>response:get_weather{value:<|\"|>18 C<|\"|>}<tool_response|>", out)
        self.assertNotIn("<tool_call>get_weather", out)   # what Loom emitted under the wrong prompt

    def test_simulate_renders_from_the_template_beside_chat_probe(self):
        # a kit's slot: chat_probe.py + the GGUF's own template, nothing else
        messages = [SYSTEM, {"role": "user", "content": "Weather in Paris?"}]
        with_template = cp.simulate(self.chat, messages, TOOLS, gen=True, template=self.template)
        self.assertEqual(with_template, self.render(messages, TOOLS))
        self.assertIn("<|tool>declaration:get_weather{", with_template)
        self.assertNotIn('{"name": "get_weather"', with_template)

    def test_a_kit_that_names_the_template_template_jinja_also_renders_from_it(self):
        # loom-community's gate renderer dirs (gate_card6.sh LC_RENDERER) call the file template.jinja
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            Path(d, "template.jinja").write_text(self.template, encoding="utf-8")
            self.assertEqual(cp.kit_template(d), self.template)
            self.assertIsNone(cp.kit_template(d + "/nope"))

    def test_a_kit_slot_auto_detects_the_template_with_no_arguments(self):
        # The path the gate actually takes, and the only link no other arm covers: a kit slot is a copy of
        # chat_probe.py beside the template, imported under its own module name, and `simulate()` is called
        # with no `template=` while `kit_template()` is called with no `here=` — so the slot has to be found
        # from `__file__`. A naming/`__file__` slip here re-breaks the gate with a green suite.
        import importlib.util
        import shutil
        import tempfile
        starter = ROOT / "skills/loom-port-llm/starter/chat_probe.py"
        messages = [SYSTEM, {"role": "user", "content": "Weather in Paris?"}]
        with tempfile.TemporaryDirectory() as d:
            shutil.copy(starter, Path(d, "chat_probe.py"))
            shutil.copy(TEMPLATE, Path(d, "chat_template.jinja"))
            spec = importlib.util.spec_from_file_location("kit_chat_probe", Path(d, "chat_probe.py"))
            assert spec is not None and spec.loader is not None
            slot = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(slot)
            self.assertEqual(slot.kit_template(), self.template)      # here=None -> __file__ -> the slot
            auto = slot.simulate(self.chat, messages, TOOLS, gen=True)  # template=None -> kit_template()
            self.assertEqual(auto, self.render(messages, TOOLS))
            self.assertIn("<|tool>declaration:get_weather{", auto)
            self.assertNotIn('{"name": "get_weather"', auto)

    def test_a_symlinked_chat_probe_finds_the_template_beside_the_link(self):
        # The latently-broken case from the review, pinned: a slot whose chat_probe.py is a symlink to the
        # starter keeps the template beside the LINK. abspath leaves the link in place and finds it;
        # realpath resolves to the starter's directory and returns None (measured both ways).
        import importlib.util
        import shutil
        import tempfile
        starter = ROOT / "skills/loom-port-llm/starter/chat_probe.py"
        with tempfile.TemporaryDirectory() as d:
            Path(d, "chat_probe.py").symlink_to(starter)
            shutil.copy(TEMPLATE, Path(d, "chat_template.jinja"))
            spec = importlib.util.spec_from_file_location("kit_chat_probe_link", Path(d, "chat_probe.py"))
            assert spec is not None and spec.loader is not None
            slot = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(slot)
            self.assertEqual(slot.kit_template(), self.template)
            messages = [SYSTEM, {"role": "user", "content": "Weather in Paris?"}]
            self.assertEqual(slot.simulate(self.chat, messages, TOOLS, gen=True), self.render(messages, TOOLS))

    def test_the_modelled_block_is_why_this_was_needed(self):
        # the card block's own model of the same request: OpenAI JSON, no <|tool> wrapper (the bug)
        modelled = cp.simulate(self.chat, [SYSTEM, {"role": "user", "content": "Weather in Paris?"}], TOOLS,
                               gen=True, enable_thinking=True)
        self.assertIn('{"name": "get_weather"', modelled)
        self.assertNotIn("<|tool>declaration:", modelled)
        self.assertNotEqual(modelled, self.render([SYSTEM, {"role": "user", "content": "Weather in Paris?"}], TOOLS))

    def test_cli_simulate_prints_the_render(self):
        import subprocess
        import tempfile
        req = {"messages": [SYSTEM, {"role": "user", "content": "Weather in Paris?"}], "tools": TOOLS,
               "bos": "<bos>"}
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(req, f)
            path = f.name
        out = subprocess.run([sys.executable, str(ROOT / "skills/loom-port-llm/starter/chat_probe.py"),
                              str(TEMPLATE), "--simulate", path], capture_output=True, text=True, check=True).stdout
        self.assertEqual(out, self.render(req["messages"], TOOLS))


if __name__ == "__main__":
    unittest.main()
