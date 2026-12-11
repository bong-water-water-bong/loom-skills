---
name: loom-agentic-gate
description: The documented front half of Loom kernel work — production witness, semantic cut, data-reuse policy, admission gate, evidence classes, and the GGUF boundary ledger/qualification ladder — read from the published docs and stated as an admission test before any design, kernel, or score.
---

# loom-agentic-gate — what must be true before the loop runs

User-owned skill. `install_skills.py` regenerates the kit's `loom-*` skills from `~/tools/loom-skills`; this file lives
outside that tree so a reinstall cannot overwrite it. **Load it by hand**: make it visible to the agent's skill root,
e.g. `ln -s "$PWD/ours/loom-agentic-gate" ~/.claude/skills/loom-agentic-gate` (or `~/.agents/skills/...`, or copy the
directory); the managed installer never copies `ours/`. Keep the link pointing at this tree so edits take effect.
Provenance: read from the published docs
(`https://rocm.github.io/hrx-system/loom/`, mirrored 2026-12-09, 1,203 pages, `MANIFEST.sha256` verified — see
`~/amd-oss/hrx-study/FACTS-loom-docs.md`), not from upstream source and not pushed anywhere.

Page refs are site-relative: `workflows/agent-driven-kernel-development` =
`https://rocm.github.io/hrx-system/loom/workflows/agent-driven-kernel-development/`.

Use this **before** `loom-optimize` step 1 and before `loom-port-llm`'s kernel tests. It costs minutes and decides
whether the loop is worth entering at all. Everything from step 1 on — leader-derived bucket budgets, ABBA on a
merge-base sha, ±2-3 % noise bands, one stop reason per lever — stays in the kit's skills.

## 1. Production witness

Freeze one record before anything is measured (`workflows/agent-driven-kernel-development`):

- **Reference** — source commit, executable sha256, model and tokenizer identity.
- **Workload** — routing distribution or live extents, tails, launch geometry. Not "a decode-shaped workload".
- **Semantic boundary** — see §2.
- **Data state** — residency and cache policy.
- **Timing state** — time domain, warmup, aggregation.

This record is the identity every later artifact carries (see §5). If two numbers disagree and their witnesses differ,
there is nothing to argue about.

## 2. Semantic cut

Say exactly which operation, including tail handling, parameter slicing and the launch itself. If the boundary is a
GGUF op, name the tensor names and byte ranges. One row may deliberately contract several GGML ops — that has to be
written down, not discovered later (`workflows/oracles/ggml-llama-cpp`, "model boundary ledger").

For a port, the ledger is per parameter tensor: GGUF tensor name, raw byte range, type, `ne[]` / `nb[]`, dtype and
alignment, the reference ops it feeds, the selected dispatch order and launch geometry. Dense GGUF is column-major
(`ne[0]` contiguous), so a row-major NPY view reverses dims; non-dense `nb[]` needs an explicit packing rule or a raw
fixture. The ledger — not `cfg.json` — is what a kernel gets checked against.

## 3. Data-reuse policy

Name the regime before comparing any score (`workflows/benchmark`, `workflows/oracles/ggml-llama-cpp`):

- **`cache-hot`** — same bindings on both sides.
- **`streaming`** — rotate enough bytes to exceed cache.
- **`model-resident`** — a complete layer/model schedule that creates its own cache state.

Record binding-ring bytes, residency and helper dispatches with the regime. Most disagreements with a leader are regime
disagreements, not kernel ones: the same lever measured **68x once and 1.0x once purely on residency**.

## 4. Admission gate

Before a design exists, state: the absolute end-to-end target, the oracle gap, the measured share of the cost being
attacked, and the **maximum recoverable benefit** — plus the condition under which the work is refused
(`workflows/agent-driven-kernel-development`). A 90 ms request against a 7 ms oracle gives a 2 ms bookkeeping cost an
88 ms optimistic bound, so local tuning is refused. "Accumulated implementation and passing tests confer no authority to
continue" — write the refusal condition down before it is needed.

## 5. Evidence classes

Three kinds, none standing alone (`workflows/compile-reports`, `guide/checks-and-benchmarks`):

- **Numerical** — cases, captured tensors, sanitizer result.
- **Compiler** — compile report, IR, manifests, ISA.
- **Physical** — uninstrumented timing, counters.

A green gate is not speed; a shorter timestamp is not correctness; fewer VGPRs are not faster.

Capture rule for the numerical class: the GGML scheduler's evaluation callback has a selection phase (`ask=true`) and a
collection phase (`ask=false`); copy tensor contents during collection, before storage reuse, and hash them; export
tensor name plus invocation ordinal, type, `ne[]`, `nb[]`. Instrumentation supplies no perf number.

## 6. Compile-time loop-schedule search (the lane our loop does not have)

Everything in `loom-optimize` starts with a GPU profile. For a queue-bound (memory-latency) kernel the cheaper move is
**before** the GPU: make each call site's read-ahead depth and unroll factor a search dimension, then let the compile
report rank the candidates (`workflows/search-loop-schedules`, `workflows/tune-loop-schedules`). Compilation and report
inspection need **no GPU and no model run** — this is the one lane that is safe on the shared box under the heavy lock.

The controls, and when each is the right experiment (`workflows/tune-loop-schedules`, "Choose the control"):

| intent | policy |
| --- | --- |
| small loop, trip count known at compile time | `unroll` |
| fixed group, runtime bounds and tails kept | `unroll(%factor)` |
| read future inputs ahead of an ordered recurrence | `pipeline(%depth)` |
| both | `pipeline(%depth) unroll(%factor)` |

Rules that decide whether a candidate is legal at all: **pipelining runs before unrolling**; depth *d* retains *d-1*
original iterations; **an unannotated loop gets no read-ahead transform**; read-ahead accepts nested `scf.if`/`scf.for`
but rejects global writes, barriers, explicit async groups, `scf.while` and source-order fences at depth > 1; a loop
containing subgroup/workgroup collectives needs **compile-time exact bounds**. Read addresses and guards may depend on
the induction variable and outer values but **not on the previous accumulator**.

Lane, in order — each step is a file you keep:

1. **Motif + entry + checks, linked once**: `loom-link motif entry checks --mode=merge --to=bc --output=X.loombc`;
   `sha256sum "$(command -v loom-compile)" X.loombc > inputs.sha256`. Template args become the search dimensions;
   defaults give a serial control (lookahead 0 ⇒ depth 1) so every grid contains its own null.
2. **Bounded sweep** — compile each candidate with `--compile-report=details`, then
   `loom-compile-report show … --format=json` and `loom-compile-report suggest …`. Sixteen combinations
   (depth 1|4 × factor 1|4 per instance) is the documented size. Generate the full bounded grid, then run the
   **controlled comparisons one instance and one policy at a time** — changing depth and factor together cannot isolate
   either effect.
3. **Read the costs before measuring**: `loop_pipelines.rows[]` (depth, `queue_records`, `values_per_record`,
   `read_count`), `target_resources.{scalar,vector}.final.register_count`, `occupancy_percent`,
   `allocation_spill_count`, `private_memory_bytes`, `code_byte_count`. Queue size measures SSA state, not speed —
   a depth-4 row with more registers and zero spills is a different claim from one with spills.
4. **`suggest` is the experiment menu, not the answer**: `[scf.compare_pipeline_depth]` names a matched comparison
   (smaller depth, incl. depth 1, unroll and workload fixed) with confidence and evidence rows. Take it to the GPU
   only for the candidates that survive step 3.
5. **Then one GPU measurement**, carrying the §7 `exp` id. Compile-only candidates get `exp` too — same witness, and it says
   in one word why a row has no tok/s.

`shortcut:` the exhaustive grid is cheap only because nothing runs; a sweep over a real port's hundreds of kernels is
still a campaign, so cap it at the kernels the profile named as queue-bound and stop at the first candidate whose
`code_byte_count`/register growth cannot pay for the queue it added.

## 7. One experiment identity across artifacts (`exp`)

The witness in §1 is a record; this makes it an **id** that survives every store the loop writes, so a number can always
be traced back (`workflows/agent-driven-kernel-development`; our stores are `perf_log.jsonl`, `bench/targets.jsonl`,
`bench/decisions.jsonl`, the campaign technique log and KB facts — none of them carry it today: `perf.py:131-132` writes
`{label, kind, time, thinking}`, `campaign.log_metrics()` writes `{ts, metric, value, commit, change, label, kept}`,
`decisions.jsonl` is `{ts, decision, chosen, rejected[]}`).

Take one id per experiment, `exp=<12 hex>` — derive it, do not invent it: sha256 over the canonically-sorted witness JSON
of §1 (`reference`, `workload`, `boundary`, `data`, `timing`) and keep the first 12 chars. Two runs with a different id
are different experiments; identical id ⇒ the only things that changed are the ones you changed on purpose.

Where the id goes, and what makes a row **traceable** (all five, or the row is worse than nothing):

| store | field | must coexist with |
| --- | --- | --- |
| `perf_log.jsonl` (perf.py) | `"exp"` (top level, one per line) | the §3 **regime**, the label, the nonce/seed |
| `bench/targets.jsonl` | `"exp"` | `commit`, `metric`, `kept` |
| `bench/decisions.jsonl` | `"exp"` | the `chosen`/`rejected` pair and the measurement each came from |
| campaign technique log (`notes/techniques.md`) | `exp` column | run id, verdict, lesson |
| KB fact | `exp:` in the body, witness under it | node it was measured at |

Rules that make it work:

- **One id per experiment, not per file.** A perf row, the decision it produced and the KB fact that outlives them all
  share the id; that is what lets `grep -R abc123def456 perf_log.jsonl bench/decisions.jsonl` reconstruct a whole
  experiment from four stores (search the id value, not `exp=`; JSON stores `"exp": "…"`, KB facts `exp: …`).
- **A reverted run keeps its id** and gets `"kept": false` — losses are evidence, and an id that vanishes with the
  rollback takes the lesson with it.
- **A regime change is a new id**, even at the same commit: §3 says residency can flip a lever between 68x and 1.0x, so
  a `cache-hot` number and a `streaming` number under one id is exactly the rumour this section forbids.
- **The witness travels with the id, minified.** `exp=<hash> witness=<path or 1-line json>`; a hash alone cannot be
  checked later and a hash whose witness is lost is a checksum of nothing.
- **Wrong id beats missing id** — if you cannot reconstruct the witness, write `exp=unknown` and say why. A guessed id is
  worse than an admitted gap, because it joins two experiments that were never the same one.

Cheap enforcement, no tooling: before posting any number, run

```sh
grep -R <id> perf_log.jsonl bench/decisions.jsonl bench/targets.jsonl notes/techniques.md
```

(the id value in each store's own spelling) and confirm every row exists. One command, and it catches the common failure
(a decision recorded without its measurement, a target or technique row without the id, or a measurement promoted to a
KB fact before it had one).

`shortcut:` this is a convention over existing JSONL writers, not a schema change, but **neither writer adds the field
for you**: `perf.py` and `campaign.log_metrics()` write fixed keys and take no `exp` argument. Post-process only the
rows the current experiment appended; never rewrite earlier rows. Record the line count before the run and filter on
it, e.g. for `perf_log.jsonl`:

```sh
n=$(wc -l < perf_log.jsonl)   # before the run
# ... run ...
jq -c --argjson n "$n" --arg e "$EXP" 'if input_line_number > $n then . + {exp:$e} else . end' \
  perf_log.jsonl > tmp && mv tmp perf_log.jsonl
```

Repeat for `bench/decisions.jsonl` and `bench/targets.jsonl`. The campaign technique log is Markdown
(`notes/techniques.md`), not JSONL: add the `exp` value to the new row's column by hand (the `jq` command does not
apply). The grep above is the enforcement; without the post-processing step the rows will not carry the id. Upgrade to
a writer-level field when a store is queried across machines and a missing `exp` must fail loudly.

## 8. Qualification ladder (ports)

Bottom-up, in this order (`workflows/oracles/ggml-llama-cpp`): scalar block decode → exact encoder bytes → raw blocks
sliced from the pinned GGUF → differential over blocks/rows/tails/strides → full semantic cut with captured tensors →
deterministic model output. Repacking before the first differential can produce a correct kernel for the wrong
deployment contract.

**Where our port tests actually sit** (measured, not assumed): `loom-port-llm/starter/make_kernel_tests.py` feeds the
kernel the **raw quantized bytes** — `save(tag + "_w", raw(name))` writes `np.asarray(T[name].data).view(np.int8)`
straight from the GGUF — and the raw matvec case compares against `dequantize()` output with
`atol(2.0e-3) rtol(2.0e-3)` (`make_kernel_tests.py` lines around 234-251); other generated cases use their own
tolerances. That is **rung 1 plus the weights of rung 3**: the format is real, the block layout is the deployment's,
but the shapes are synthetic
(`rng.standard_normal((tg, K))` inputs, one tensor per `(format, K)` pair) rather than the model's own rows, tails and
strides. Two gaps follow from that, and they are the ones to close:

1. **Tails and strides.** A differential drawn from the pinned GGUF's own rows at its real `ne[]`/`nb[]` catches the
   row-tail and stride mistakes a `(tg, K)` reshape of the same tensor cannot. Take the slice by byte range from the
   tensor's `nb`, not by re-deriving a shape.
2. **The access sanitizer.** `run_kernel_tests.sh` passes only `--device` and has no sanitizer switch (its line 21 is a
   stderr filter, not a `KTEST_LOOM_ARGS` example). Run the differential case directly with the command below
   (`loom-test FILE.loom --case=@raw_gguf_differential --device=amdgpu --sanitizer=access`), or add the option to the
   runner: an out-of-bounds read that happens to land in the same tensor passes a numeric comparison and fails the
   sanitizer, and that failure is the one worth having before a model run.

Read the ladder from the bottom each time a new kernel or format appears, and do not skip rung 3 because rung 1 is green:
`numpy → dequantize → @@` proves the arithmetic, `GGUF row → kernel → same row` proves the *deployment contract*.

Prove the lowered physical envelope rather than assuming it:
`loom-test FILE.loom --case=@raw_gguf_differential --device=amdgpu --sanitizer=access`. `check.benchmark` cases name a
slice of already-proven work (`guide/checks-and-benchmarks`) — plan with
`loom-benchmark ... --dry-run --output=plan.json` before compiling.


## 9. Reference-oracle capture (RADV / native schedule)

Our loop profiles our own program and reads our own ISA; it never captures what the **reference** actually dispatched
(`workflows/oracles/radv`, `workflows/oracles/native-schedule`). That makes "our kernel is faster" a claim about a
different schedule. Before a kernel campaign, freeze the reference dispatch:

- **Pick the pipeline the deployment uses** (Vulkan/RADV vs the native AMDGPU lowering) and record the executable
  identity, the dispatch grid/workgroup, the selected pipeline's native code and the boundary around the op being
  replaced. The two lowerings can differ in wave size, bounds handling and instruction mix; an oracle from the wrong
  one is not an oracle.
- **Raise the largest stable Low boundary first**, not the best-looking line. A boundary that moves under a legal
  input — a tail, a different alignment, the next shape — is not stable and cannot anchor a score.
- **Minimise first divergence.** Compare in the reference's own units (dispatch, native instruction, register) and stop
  at the first place our output or schedule differs; later differences are consequences, not separate findings.

A reference capture is evidence of *what the reference did*, not a performance number; pair it with §5's classes.

## 10. Regime bounding probes (before the hill climb)

A score is only meaningful inside the regime it was measured in (§3). Before a hill climb, run three **bounding
probes** and keep an artifact for each proving the probe preserved the mechanism it claims to isolate
(`workflows/benchmark`, `workflows/oracles/ggml-llama-cpp`):

- **Load-only** — the dispatch and its addressing without the arithmetic; bounds the memory path and shows whether the
  kernel is load- or compute-bound.
- **Cache-resident** — the working set held in the intended cache/ring; the same kernel with a rotating working set
  must move, or the "cache" claim is unproven.
- **Dispatch-only** — submit and retire the work without consuming the result; bounds launch/synchronisation overhead
  and gives the floor a full-model score cannot go below.

Each probe is a **ceiling check, not a candidate**: if the full model cannot approach the probe's bound, the next
optimisation is not in the kernel. Record the probe's `exp` (§7) like any other experiment; a probe that changes the
mechanism is a new experiment, not a lower number.

`shortcut:` this closes the docs' front half (witness, cut, data-reuse, admission, evidence, schedule search,
experiment identity, qualification ladder, reference oracle, regime probes). The per-target specifics stay in
`FACTS-loom-docs.md`; go there when a target, not the gate, is the question.
