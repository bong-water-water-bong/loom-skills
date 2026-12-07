"""Unit tests of raw_from_chat's channel reconstruction (bench_common.Package): python test_raw_from_chat.py

The harmony case is engine#3876: gpt-oss-20b's prompt ends "<|start|>assistant", so the reply writes its own
"<|channel|>analysis<|message|>" ... "<|end|><|start|>assistant<|channel|>final<|message|>" headers and the analysis
comes back as reasoning_content. Rebuilding only the content dropped that channel, so all 24 compare rows were
"unpublished" (reply cut inside the analysis) or "not in golden top-5" (golden starts with the analysis header).
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bench_common as P  # noqa: E402

R, A = "The user asks. So answer.", "Paris"
HARMONY_PROMPT = '<|start|>user<|message|>hi<|end|><|start|>assistant'
HARMONY = {   # loom-draft/unsloth-gpt-oss-20b-loom llm_config.json "chat", the fields this rebuild reads (read from the
    # card, not invented: generation_prompt differs from assistant_prefix, which is what says the prompt leaves the
    # channel to the model)
    "thinking": "always", "thinking_default": True, "starts_in_reasoning": False,
    "generation_prompt": "<|start|>assistant", "generation_prompt_plain": "<|start|>assistant",
    "think_open": "<|channel|>analysis<|message|>", "think_end": "<|end|>", "think_close": "<|end|>",
    "assistant_prefix": "<|start|>assistant<|channel|>final<|message|>", "content_call_separator": "",
}
GEMMA = {   # fleet/unsloth-gemma-4-12B-it-loom: the prompt already opens (and closes) the thought channel
    "generation_prompt": "<|turn>model\n",
    "thinking": "toggle", "thinking_default": False, "starts_in_reasoning": False,
    "think_open": "<|channel>thought\n", "think_end": "<channel|>", "think_close": "\n<channel|>",
    "assistant_prefix": "<|turn>model\n", "content_call_separator": "",
}
QWEN = {   # fleet/unsloth-Qwen3-4B-Instruct-2507-loom: the prompt opens the answer turn
    "generation_prompt": "<|im_start|>assistant\n",
    "thinking": "never", "thinking_default": False, "starts_in_reasoning": False,
    "think_open": "<think>\n", "think_end": "</think>", "think_close": "\n</think>\n\n",
    "assistant_prefix": "<|im_start|>assistant\n", "content_call_separator": "\n",
}


QWEN3THINK = {   # fleet/ggml-org-Qwen3-4B-loom: gen opens "<think>\n" but assistant_prefix is only the turn, so
    # head[len(gen):] is "" -- the 32 cards the harmony branch must NOT reach (pi-npuload review)
    "generation_prompt": "<|im_start|>assistant\n<think>\n", "thinking": "toggle", "thinking_default": True,
    "starts_in_reasoning": False, "think_open": "<think>\n", "think_end": "</think>", "think_close": "\n</think>\n\n",
    "assistant_prefix": "<|im_start|>assistant\n", "content_call_separator": "\n",
}


def raw(chat, message, finished, thinking=None, prompt=None):
    """raw_from_chat over a chat block alone (Package's constructor needs a tokenizer)."""
    pkg = object.__new__(P.Package)
    pkg.chat = chat
    return P.Package.raw_from_chat(pkg, message, finished, thinking, prompt)


REPLY = {"role": "assistant", "content": A, "reasoning_content": R}
CASES = [   # (name, chat, message, finished, thinking, prompt, expected)
    ("harmony: both channels rebuilt", HARMONY, REPLY, True, None, HARMONY_PROMPT,
     "<|channel|>analysis<|message|>" + R + "<|end|><|start|>assistant<|channel|>final<|message|>" + A),
    ("harmony: cut inside the analysis, no answer yet", HARMONY, {"content": "", "reasoning_content": R}, False, None,
     HARMONY_PROMPT, "<|channel|>analysis<|message|>" + R),
    # a reply with no analysis still writes the final header: its text is the answer, and the answer alone does not say
    # which channel the model chose (pi-npuload on fork#11)
    ("harmony: no reasoning_content (answered in the final channel)", HARMONY, {"content": A}, True, None,
     HARMONY_PROMPT, "<|channel|>final<|message|>" + A),
    ("harmony: thinking off", HARMONY, REPLY, True, False, HARMONY_PROMPT,
     "<|channel|>final<|message|>" + A),
    # the declared property, not a heuristic: a card whose generation prompt IS its assistant_prefix has already opened
    # the channel, so nothing is rebuilt even though the reply carries reasoning_content (Loom's own Gemma 4 card)
    ("gemma 4: the card says the prompt opened the channel, nothing is rebuilt", GEMMA, REPLY, True, True,
     "<|turn>model\n<|channel>thought\n", A),
    # and a card that does not declare generation_prompt at all keeps the old behaviour
    ("a card without generation_prompt: the old paths", {k: v for k, v in GEMMA.items() if k != "generation_prompt"},
     REPLY, True, True, "<|turn>model\n<|channel>thought\n", A),
    # nothing arrived in the analysis channel: same branch as "answered in the final channel", and it must not emit an
    # empty thought channel ("<|channel>thought\n<channel|>") that the base model never saw
    ("gemma 4: no reasoning_content, the turn is not rebuilt", GEMMA, {"content": A}, True, True,
     "<|turn>model\n<|channel>thought\n", A),
    ("qwen: the prompt already opened the answer turn", QWEN, REPLY, True, True,
     "<|im_start|>assistant\n", A),
    # the card shape pi-npuload's review named: assistant_prefix is SHORTER than generation_prompt, so
    # head[len(gen):] is "" and the harmony branch must not fire. It rebuilds no close for {"content"} alone, and this
    # arm does not pin WHICH path it takes -- pi-npuload's report of a lost "</think>" here did not reproduce on the
    # merged code, so the arm only says the answer still reaches the wire (see the reply, not a claim about the close)
    ("qwen3 thinking on, no reasoning_content: the starts_in_reasoning path, not the harmony branch", QWEN3THINK,
     {"content": A}, True, True, "<|im_start|>assistant\n<think>\n", A),   # same answer on both sides of the guard
    ("no prompt given: nothing is invented", HARMONY, REPLY, True, None, None, A),
]

bad = 0
for name, chat, msg, fin, think, prompt, want in CASES:
    got = raw(chat, msg, fin, think, prompt)
    if got == want:
        print(f"ok   {name}")
    else:
        bad += 1
        print(f"FAIL {name}\n     want {want!r}\n     got  {got!r}")
print(f"test_raw_from_chat: {'ok' if not bad else f'{bad} case(s) FAILED'}")
sys.exit(1 if bad else 0)
