# Third-party material

- `skills/loom-benchmark/data/doc_*.txt` are concatenations of the Loom
  documentation (`loom/docs/src/**/*.md`) from
  [ROCm/hrx-system](https://github.com/ROCm/hrx-system), licensed under
  Apache-2.0. They are excerpts used as real-text benchmark prompts.
- `skills/loom-demo-ui/ui/short.mp3` is the moonshine test recording (re-encoded from WAV)
  (`model/moonshine-ai/moonshine-streaming-tiny/test/short.pcm`) from
  [ROCm/hrx-loom-library](https://github.com/ROCm/hrx-loom-library), licensed under
  MIT (Copyright (c) 2026 AMD ROCm Software), wrapped in a WAV header.
- `skills/loom-port-llm/starter/templates/*.loom` and parts of the generated kernels
  (Q4_K/Q6_K decode helpers, the text-service glue) are adapted from
  ROCm/hrx-loom-library (MIT), in particular `program/text/qwen3_8/` and
  `motif/format/ggml/`.
- `tests/data/gemma4-26b-chat-template.jinja` is the `tokenizer.chat_template` metadata
  string of `lmstudio-community/gemma-4-26B-A4B-it-GGUF@f6e67478`
  (`gemma-4-26B-A4B-it-Q4_K_M.gguf`), reproduced byte for byte (sha256
  `6a1015c47ccfcfa67c3b772385bccee357a4d37c3cda37bd202e9047f391ab82`) under the
  [Gemma Terms of Use](https://ai.google.dev/gemma/terms) that model ships under. It is
  a test fixture: the renderer test (engine#3879) renders it and the kit uses the same
  string as `chat_template.jinja` in a Gemma 4 package's kit.
