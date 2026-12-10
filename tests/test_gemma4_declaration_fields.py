"""A card's declaration tags and its tools wrapper are one thing, spelled consistently (engine#3879).

Gemma 4's chat block names its declaration syntax twice: `tool_decl_open`/`tool_decl_close` (`<|tool>`, `<tool|>`),
read by the kit controller through `@@HEX_CHAT:tool_decl_open@@`
(`reference/gemma4-example/chat/gemma4.loom:14,16`), and `tools_prefix`/`tools_suffix`, which the generic
`@tools_body` (`starter/templates/control.loom`) substitutes from `chat["tools_prefix"]`/`["tools_suffix"]`
(`build.py:784`).  Every Gemma 4 card in `fleet/` carried the first pair and left the second empty, so the same
block rendered `<|tool>declaration:…<tool|>` under the controller and bare OpenAI JSON under the generic renderer —
the mis-render the issue recorded.

`build.py` now derives the wrapper from the tags, and this test pins the result on the shipped cards: both ways of
rendering one tool prompt must agree on where each declaration opens and closes, and on which declarations, in which
order.  They cannot agree byte for byte — this model prints declarations as OpenAI JSON and cannot express
`declaration:NAME{…}` with `<|"|>` quoting (chat_probe.py's `simulate_template` note) — so the difference is asserted
rather than left to be discovered.
"""
import json
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "tests/data/gemma4-26b-chat-template.jinja"
FLEET = ROOT / "fleet"
sys.path.insert(0, str(ROOT / "skills/loom-port-llm/starter"))
try:
    import chat_probe as cp  # noqa: E402
except ImportError:   # the starter needs jinja2
    cp = None

SYSTEM = {"role": "system", "content": "You are a helpful assistant. Use the tools when they help."}
PROMPT = [SYSTEM, {"role": "user", "content": "Weather in Paris?"}]
TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city.",
     "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
    {"type": "function", "function": {"name": "calculator", "description": "Evaluate an arithmetic expression.",
     "parameters": {"type": "object", "properties": {"expression": {"type": "string"}},
                    "required": ["expression"]}}},
]
# the model's template opens a declaration with `declaration:NAME{`, the block model with `{"name": "NAME"`
DECLARATION = re.compile(r'<\|tool>(?:declaration:|\{\s*"name":\s*")([^"{]+)')


def cards():
    """(name, chat block) for every shipped card, so a new one cannot skip the check."""
    for path in sorted(FLEET.glob("*/llm_config.json")):
        yield path.parent.name, json.loads(path.read_text(encoding="utf-8"))["chat"]


def declarations(rendered):
    """The declared names, in order, from a rendered system turn."""
    return [m.group(1) for m in DECLARATION.finditer(rendered)]


class DeclarationFieldsTest(unittest.TestCase):
    def test_no_card_carries_a_controller_tag_without_its_wrapper(self):
        # the pre-fix Gemma 4 cards: tool_decl_open='<|tool>' with tools_prefix='' rendered bare JSON generically
        wrong = [f"{name}: tool_decl_open={chat.get('tool_decl_open')!r} tools_prefix={chat.get('tools_prefix')!r} "
                 f"tool_decl_close={chat.get('tool_decl_close')!r} tools_suffix={chat.get('tools_suffix')!r}"
                 for name, chat in cards()
                 if chat.get("tool_decl_open") or chat.get("tool_decl_close")
                 for tag, wrapper in (("tool_decl_open", "tools_prefix"), ("tool_decl_close", "tools_suffix"))
                 if chat.get(tag) and chat.get(wrapper) != chat[tag]]
        self.assertEqual(wrong, [], "a card names its declaration tags twice, in two spellings:\n" + "\n".join(wrong))


@unittest.skipUnless(cp, "needs jinja2 (the starter's chat_probe)")
class BothWaysTest(unittest.TestCase):
    """One tool prompt rendered through the card's block and through the model's own template."""

    @classmethod
    def setUpClass(cls):
        cls.chat = json.loads((FLEET / "lmstudio-community-gemma-4-26B-A4B-it-loom" / "llm_config.json")
                              .read_text(encoding="utf-8"))["chat"]
        cls.template = TEMPLATE.read_text(encoding="utf-8")

    def both(self, tools):
        block = cp.simulate(self.chat, PROMPT, tools, gen=True, enable_thinking=False)
        templ = cp.simulate(self.chat, PROMPT, tools, gen=True, enable_thinking=False, template=self.template)
        return block, templ

    def test_the_generic_wrapper_is_the_controllers_tags(self):
        # what build.py derives and the cards now carry, so neither renderer can drop or move the wrapper
        self.assertEqual(self.chat["tools_prefix"], self.chat["tool_decl_open"])
        self.assertEqual(self.chat["tools_suffix"], self.chat["tool_decl_close"])

    def test_one_tool_renders_both_ways_in_the_same_place(self):
        # one tool, because the wrapper is the same thing for one declaration and a different thing for several
        # (the arm below pins that): both ways must open it with the card's tag, name the same tool, close it
        block, templ = self.both(TOOLS[:1])
        self.assertEqual(declarations(block), ["get_weather"])
        self.assertEqual(declarations(block), declarations(templ))
        for rendered in (block, templ):
            self.assertEqual(rendered.count("<|tool>"), 1, rendered[:200])
            self.assertEqual(rendered.count("<tool|>"), 1, rendered[:200])
            self.assertLess(rendered.index("<|tool>"), rendered.index("<tool|>"))

    def test_the_two_ways_differ_only_in_the_declaration_body(self):
        # kept explicit: the block prints OpenAI JSON, the model's template prints `declaration:NAME{...}` with
        # `<|"|>` quoting — the reason renderer v2 prefers the template, and why this is not a byte comparison
        block, templ = self.both(TOOLS[:1])
        self.assertIn('<|tool>{"name": "get_weather"', block)
        self.assertIn('<|tool>declaration:get_weather{', templ)
        self.assertIn('<|"|>Current weather for a city.<|"|>', templ)
        self.assertNotIn("declaration:", block)

    def test_several_declarations_diverge_in_the_wrapper_too(self):
        # The limit the tags cannot fix: the generic @tools_body wraps the whole printed set once
        # (templates/control.loom: <prefix> + lines + <suffix>), while the controller wraps each declaration
        # (gemma4.loom @g4_declaration_of). Pinned so nobody reads "carried consistently" as "equal renders".
        block, templ = self.both(TOOLS)
        self.assertEqual(declarations(templ), ["get_weather", "calculator"])
        self.assertIn('"name": "get_weather"', block)      # both tools are there, inside one wrapper
        self.assertIn('"name": "calculator"', block)
        self.assertEqual((block.count("<|tool>"), block.count("<tool|>")), (1, 1), block[:300])
        self.assertEqual((templ.count("<|tool>"), templ.count("<tool|>")), (2, 2), templ[:300])


if __name__ == "__main__":
    unittest.main()
