"""The kit's call_format "minicpm": a Hermes JSON call in the model family's own tags (engine#3747).

MiniCPM-family weights answer in `<function-call>{"name": ...}</function-call>` (MiniCPM4, Playable1) or
`<response>...</response>` (MiniCPM-o 2.6) while the GGUF inherits a Qwen template that prints `<tool_call>`, so the
format cannot be derived from the template: the package declares it (call_format + calls_open/calls_close) and the kit
renders and parses it. These tests pin the declared rendering, the derivation for a template that does print the tags,
and the three places the format has to exist (probe, build, control program).
"""
import ast
import importlib.util
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STARTER = ROOT / "skills" / "loom-port-llm" / "starter"
sys.path.insert(0, str(STARTER))

HAVE = all(importlib.util.find_spec(m) for m in ("jinja2",))

if HAVE:
    import chat_probe


# What the weights printed, recorded from the stage-6 smoke gate on strixhalo
# (/data/dev/cl-ports/logs/playable1.log, minicpm-o-2.6-vision.log): the model's own two-space indent is part of
# the transcript, the kit prints the compact JSON the Hermes format prints.
OBSERVED = {
    "<function-call>": "<function-call>\n  {\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</function-call>",
    "<response>": "<response>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</response>",
}

CALL = {"name": "get_weather", "arguments": {"city": "Paris"}}

# MiniCPM-o 2.6's own chat template, copied from the GGUF the port uses (tokenizer.chat_template of
# Model-7.6B-Q4_K_M.gguf). It prints <tool_call> — that is what the packager derived, and what the weights do not
# answer in. Swapping the tag is the template the family would ship if it printed the format its weights emit.
MINICPM_TEMPLATE = (ROOT / "tests" / "data" / "minicpm-o-2.6-chat_template.jinja").read_text()


def template(tag="tool_call"):
    """The packager's template with its call tags renamed (the tags only: `tool_call` is also a loop variable)."""
    if tag == "tool_call":
        return MINICPM_TEMPLATE
    return MINICPM_TEMPLATE.replace("<tool_call>", f"<{tag}>").replace("</tool_call>", f"</{tag}>")


def declared(tags=("<function-call>", "</function-call>")):
    """A package's chat block: ChatML prefixes plus the declared MiniCPM call format (what llm_config.json carries)."""
    return {"bos": "", "system_prefix": "<|im_start|>system\n", "suffix": "<|im_end|>\n",
            "user_prefix": "<|im_start|>user\n", "assistant_prefix": "<|im_start|>assistant\n", "default_system": "",
            "trim_content": False, "think_open": "", "think_close": "", "history_think": "nonempty",
            "history_think_scope": "after_last_query", "generation_prompt": "<|im_start|>assistant\n",
            "generation_prompt_plain": "<|im_start|>assistant\n", "thinking": "never", "thinking_default": False,
            "starts_in_reasoning": False, "think_end": "</think>", "tools_prefix": "", "tools_suffix": "",
            "tool_line_prefix": "", "tool_separator": "", "tools_system_separator": "", "tools_after_system": True,
            "tools_function_only": True, "call_format": "minicpm", "calls_open": tags[0], "calls_close": tags[1],
            "call_end": "", "call_marker": tags[0], "content_call_separator": "", "call_separator": "",
            "tool_turn_prefix": "", "tool_item_prefix": "", "tool_item_suffix": "", "tool_turn_suffix": "",
            "terminal": "<|im_end|>"}


@unittest.skipUnless(HAVE, "needs jinja2")
class DeclaredFormat(unittest.TestCase):
    def test_renders_the_text_the_weights_emit(self):
        for open_tag, observed in OBSERVED.items():
            close_tag = open_tag.replace("<", "</")
            block = declared((open_tag, close_tag))
            rendered = chat_probe.render_call(block, CALL)
            # The kit prints the compact JSON the Hermes format prints; the transcript carries the model's own
            # two-space indent (playable1.log). Same tags, same JSON, whitespace only.
            self.assertEqual(rendered,
                             open_tag + '\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n' + close_tag)
            self.assertEqual(" ".join(rendered.split()), " ".join(observed.split()))

    def test_several_calls_keep_one_tag_pair_each(self):
        block = declared()
        calls = chat_probe.render_calls(block, [{"function": CALL}, {"function": {"name": "search", "arguments": {"query": "louvre hours"}}}])
        self.assertEqual(calls.count("<function-call>"), 2)
        self.assertEqual(calls.count("</function-call>"), 2)
        self.assertTrue(calls.startswith("<function-call>") and calls.endswith("</function-call>"))

    def test_an_agent_loop_renders_calls_and_tool_results_in_the_declared_tags(self):
        block = declared()
        msgs = [{"role": "user", "content": "Weather in Paris?"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "call_0", "type": "function", "function": CALL}]},
                {"role": "tool", "tool_call_id": "call_0", "content": "sunny"}]
        text = chat_probe.simulate(block, msgs, chat_probe.TOOLS, gen=True)
        self.assertIn("<function-call>", text)
        self.assertIn("</function-call><|im_end|>", text)


@unittest.skipUnless(HAVE, "needs jinja2")
class Derivation(unittest.TestCase):
    def test_a_template_that_prints_the_tags_derives_minicpm(self):
        chat, notes = chat_probe.derive(template("function-call"))
        self.assertEqual(chat["call_format"], "minicpm")
        self.assertEqual((chat["calls_open"], chat["calls_close"]), ("<function-call>", "</function-call>"))
        self.assertEqual(chat["call_marker"], "<function-call>")
        results = chat_probe.verify(template("function-call"), chat)
        self.assertEqual([(n, d) for n, ok, d in results if ok is False], [])
        self.assertTrue(any(ok for _, ok, _ in results))

    def test_the_same_template_with_tool_call_tags_derives_hermes(self):
        # MiniCPM's GGUF carries this Qwen template (it prints <tool_call>): the block has to declare the format
        # because the template cannot say what the weights answer in.
        chat, _ = chat_probe.derive(template("tool_call"))
        self.assertEqual(chat["call_format"], "hermes")


class KitWiring(unittest.TestCase):
    def test_build_maps_the_format_to_the_control_program(self):
        tree = ast.parse((STARTER / "build.py").read_text())
        formats = next(ast.literal_eval(n.value) for n in tree.body
                       if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "CALL_FORMATS")
        self.assertEqual(formats["minicpm"], 6)
        self.assertEqual(len(set(formats.values())), len(formats), "the control program switches on these numbers")

    def test_control_program_has_a_6_branch_for_rendering_and_parsing(self):
        text = (STARTER / "templates" / "control.loom").read_text()
        self.assertEqual(text.count("scalar.constant 6 : i32"), 4)   # render_tool, parse_tools, chat_message, complete_text
        self.assertIn("func.def @json_calls(%response: buffer, %call_open: buffer, %call_close: buffer)", text)
        self.assertNotIn("@hermes_calls", text)

    def _declared_default(self, chat):
        """Run build.py's declared-minicpm block (the module-level `if` that reads call_marker) on CHAT."""
        tree = ast.parse((STARTER / "build.py").read_text())
        block = [n for n in tree.body if isinstance(n, ast.If) and "minicpm" in ast.unparse(n.test)
                 and "call_marker" in ast.unparse(n.test)]
        self.assertEqual(len(block), 1, "build.py has one declared-minicpm call_marker default")
        exec(compile(ast.Module(body=block, type_ignores=[]), "build.py", "exec"), {"print": lambda *a, **k: None}, {"chat": chat})
        return chat

    def test_a_declared_block_gets_the_call_marker_of_its_tags(self):
        # engine#3747 probe (Playable1): call_format + calls_open/calls_close declared, call_marker left at <tool_call>,
        # so the served model's <function-call> answer was read as plain text and the smoke tool call failed.
        chat = self._declared_default({"call_format": "minicpm", "calls_open": "<function-call>",
                                       "calls_close": "</function-call>", "call_marker": "<tool_call>"})
        self.assertEqual(chat["call_marker"], "<function-call>")
        chat = self._declared_default({"call_format": "minicpm", "calls_open": "<response>", "calls_close": "</response>"})
        self.assertEqual(chat["call_marker"], "<response>")

    def test_the_default_leaves_other_formats_and_explicit_markers_alone(self):
        chat = self._declared_default({"call_format": "hermes", "calls_open": "", "call_marker": "<tool_call>"})
        self.assertEqual(chat["call_marker"], "<tool_call>")
        chat = self._declared_default({"call_format": "minicpm", "calls_open": "<function-call>", "call_marker": "<fc>"})
        self.assertEqual(chat["call_marker"], "<fc>")


if __name__ == "__main__":
    unittest.main()
