#!/bin/bash
# Nightly correctness gates on one published loom-fun card: deterministic, no LLM agent and no skill run.
# Fetches the latest card from Hugging Face, serves it, runs gates.sh (LEVEL=full by default) against the
# llama.cpp reference build the card was measured with. Correctness gates only: a card's DevLab perf session comes
# from a devlab-perf job (loom-fleet reference/publish.md step 3).
# Run by .github/workflows/nightly-gates.yml (one matrix job per card); runs by hand on any Strix Halo:
#
#   [LEVEL=full|quick|dev|fast] [WORK=~/loom-nightly] .github/scripts/nightly_gates.sh loom-fun/<card-repo>
#
# The card must be listed in .github/nightly-models.json (memory_bytes, reference example kit, llama.cpp build).
# Environment (all optional):
#   LEVEL         gates.sh level (default full)
#   WORK          work root (default ~/loom-nightly); this card uses WORK/<slug>/{pkg,bench,out,...}
#   LOOM_ROOT     Loom install with .venv and .tools (default WORK/loom; installed by install_loom.sh if missing).
#                 A card whose llm_config.json pins an SDK ("sdk": hrx-loom wheel) gets its own root next to it
#                 (loom-setup/scripts/ensure_sdk.sh)
#   LOOM_VERSION  hrx-loom version for a fresh install (default: the card's SDK pin, else install_loom.sh's validated
#                 version; set explicitly it overrides the pin)
#   LLAMACPP_DIR  a llama.cpp ROCm build to use instead of fetching the card's release
#   LLAMA_ROOT    where releases are unpacked (default WORK/llamacpp)
#   MATERIALIZE   loom-fetch --materialize (default copy; share avoids a second copy of the GGUFs)
#   FETCH_CACHE   loom-fetch --cache (default: loom-fetch's own)
#   LOOM_PORT / LLAMA_PORT   default 8160 / 8130
#   CLEAN=1       delete the fetched package (the GGUF copies) and FETCH_CACHE at exit
# Writes WORK/<slug>/out: gates.json, gates.out, gates_*.log, summary.json, serve.log.
# Every server this script or gates.sh starts is stopped at exit (state dirs under WORK/<slug>).
set -uo pipefail
repo=${1:?usage: nightly_gates.sh loom-fun/CARD_REPO}
here=$(cd "$(dirname "$0")/../.." && pwd); SK=$here/skills
B=$SK/loom-benchmark/scripts; SV=$SK/loom-setup/scripts
level=${LEVEL:-full}
WORK=${WORK:-$HOME/loom-nightly}; mkdir -p "$WORK"; WORK=$(cd "$WORK" && pwd)
read -r slug mem kit tag < <(python3 - "$here/.github/nightly-models.json" "$repo" <<'EOF'
import json, sys
m = next((m for m in json.load(open(sys.argv[1]))["models"] if m["repo"] == sys.argv[2]), None)
if m is None:
    sys.exit(f"{sys.argv[2]} is not in .github/nightly-models.json")
print(m["slug"], m["memory_bytes"], m.get("kit") or "-", m["llamacpp"])
EOF
) || exit 2
D=$WORK/$slug; pkg=$D/pkg; bench=$D/bench; out=$D/out
mkdir -p "$D" "$bench" "$out"
export LOOM_SERVE_STATE=$D/state LLAMACPP_STATE=$D/llstate PYTHONDONTWRITEBYTECODE=1
LOOM_PORT=${LOOM_PORT:-8160}; LLAMA_PORT=${LLAMA_PORT:-8130}; url=http://127.0.0.1:$LOOM_PORT
t0=$(date +%s)
step() { echo "== $* ($(date +%T), +$(( $(date +%s) - t0 ))s)"; }

cleanup() {
  for f in "$LOOM_SERVE_STATE"/*.pid; do [ -f "$f" ] && "$SV/stop.sh" "$(basename "$f" .pid)" >/dev/null 2>&1; done
  "$B/llamacpp_server.sh" --stop "$LLAMA_PORT" >/dev/null 2>&1
  cp "$LOOM_SERVE_STATE"/*.log "$LLAMACPP_STATE"/*.log "$out/" 2>/dev/null
  if [ "${CLEAN:-0}" = 1 ]; then
    rm -rf "$pkg"; [ -n "${FETCH_CACHE:-}" ] && rm -rf "$FETCH_CACHE"
    echo "removed the fetched package${FETCH_CACHE:+ and $FETCH_CACHE}"
  fi
  ss -ltn 2>/dev/null | grep -qE ":($LOOM_PORT|$LLAMA_PORT) " && echo "WARNING: port $LOOM_PORT or $LLAMA_PORT still listening"
  echo "nightly_gates.sh: servers stopped"
}
trap cleanup EXIT

# 1. Loom SDK (hrx-loom[hf]) + tools venv, as loom-setup installs them: the SDK the card pins (its llm_config.json),
# else the default
base=https://huggingface.co/$repo/resolve/main
curl -fsSL --retry 3 "$base/llm_config.json" -o "$out/llm_config.json" || { echo "FAIL: no llm_config.json in $repo"; exit 1; }
step "Loom SDK"
root=$("$SV/ensure_sdk.sh" "${LOOM_ROOT:-$WORK/loom}" "$out/llm_config.json") || exit 1
export LOOM_ROOT=$root VENV=$root/.venv
echo "hrx-loom $("$root/.venv/bin/python" -c 'import importlib.metadata as m; print(m.version("hrx-loom"))')"

# 2. The latest card. loom-fetch installs the files model.json lists; llm_config.json (the gates' view of the
# port: chat format, vision, drafter) and info.json (the published numbers) come from the repo next to it.
step "fetch $repo"
rm -rf "$pkg"
"$root/.venv/bin/loom-fetch" "$base/model.json" --no-input --materialize="${MATERIALIZE:-copy}" \
  ${FETCH_CACHE:+--cache "$FETCH_CACHE"} --output="$pkg" || { echo "FAIL: loom-fetch"; exit 1; }
for f in llm_config.json info.json; do curl -fsSL --retry 3 "$base/$f" -o "$pkg/$f" || [ $f = info.json ] || exit 1; done
curl -fsSL --retry 3 "$base/model.json" -o "$out/model.json"
# The published llm_config.json names its GGUFs by file name; the gates read them (GGUF metadata, the llama.cpp
# reference, the projector), so point them at this installation's parameter/ files.
python3 - "$pkg" <<'EOF'
import json, os, sys
p = sys.argv[1]; f = os.path.join(p, "llm_config.json"); c = json.load(open(f))
def fix(d, k):
    if isinstance(d, dict) and isinstance(d.get(k), str):
        q = os.path.join(p, "parameter", os.path.basename(d[k]))
        if os.path.exists(q):
            d[k] = q
fix(c, "gguf"); fix(c.get("vision"), "mmproj")
for k in ("draft", "drafter", "assistant", "mtp"):
    fix(c.get(k), "gguf")
json.dump(c, open(f, "w"), indent=1)
print("model", c["model_id"], "gguf", c["gguf"], "vision", bool(c.get("vision")), "draft", bool(c.get("draft")),
      "thinking", c["chat"].get("thinking"))
EOF
gguf=$(python3 -c "import json; print(json.load(open('$pkg/llm_config.json'))['gguf'])")
# The card's README states the --memory_bytes it was validated with; a republished card may change it.
readme_mem=$(curl -fsSL --retry 3 "$base/README.md" 2>/dev/null | grep -o -- '--memory_bytes=[0-9]*' | head -1 | cut -d= -f2)
[ -n "$readme_mem" ] && [ "$readme_mem" != "$mem" ] && { echo "memory_bytes: $readme_mem from the card's README (nightly-models.json: $mem)"; mem=$readme_mem; }
[ -f "$gguf" ] || { echo "FAIL: $gguf missing after loom-fetch"; exit 1; }

# 3. The reference example's kit: its chat_probe renders and parses this card's chat format for the gates
if [ "$kit" != - ]; then
  step "kit: $kit example"
  rm -rf "$D/kit"; "$SK/loom-port-llm/reference/apply_example.sh" "$kit" "$D/kit" | tail -1 || exit 1
  export LOOM_KIT=$D/kit
fi

# 4. The llama.cpp reference build the card was measured with. The reference cache key names the build by its
# tag, not its path, so a cache restored on another runner still matches.
if [ -z "${LLAMACPP_DIR:-}" ]; then
  step "llama.cpp $tag"
  LLAMACPP_DIR=$("$B/fetch_llamacpp.sh" "${LLAMA_ROOT:-$WORK/llamacpp}" "$tag" | tail -1) || exit 1
fi
export LLAMACPP_DIR LLAMA_CACHE_BUILD=${LLAMA_CACHE_BUILD:-$tag}
echo "llama.cpp: $LLAMACPP_DIR (cache key build: $LLAMA_CACHE_BUILD)"

# 5. Serve
# served as the card's Strix Halo Quick start serves it (the device's card.serve_args, e.g. --pool_backing=fixed: no --memory_bytes; the budget
# then only bounds memcheck; + --parameter_mode=preload for a package whose weights fit the Strix host copy limit, card_lib.package_serve_args)
gsa=$(python3 -I -c "import sys; sys.path.insert(0, sys.argv[1]); import card_lib; print(' '.join(card_lib.package_serve_args('strix-halo', sys.argv[2])))" "$B/card" "$pkg") || { echo "FAIL: card_lib serve_args"; exit 1; }
step "serve ($mem bytes${gsa:+ as memcheck bound; $gsa})"
if [ -n "$gsa" ]; then LOOM_MEMNEED=$mem "$SV/serve.sh" "nightly-$slug" "$LOOM_PORT" amdgpu none "$pkg/model.json" -- $gsa | tail -3 || exit 1
else "$SV/serve.sh" "nightly-$slug" "$LOOM_PORT" amdgpu "$mem" "$pkg/model.json" | tail -3 || exit 1; fi
curl -sf "$url/v1/models" >/dev/null || { echo "FAIL: loom-serve is not answering"; exit 1; }

# 6. Gates (FORCE=1: a nightly verdict never reuses an earlier pass)
# gates.out is the whole run's output, so one consumer that reads the file it is writing turns it into a feedback
# loop: on 2026-12-09 that wrote 888 GB in 90 minutes on strixhalo and left /data five minutes from ENOSPC
# (engine#4084). The cap is kernel-enforced (RLIMIT_FSIZE) and applies to the ONE process that writes gates.out --
# a `cat` at the end of a pipe, not the gate run -- because the limit is per process and inherited: capping the whole
# run also capped every file the gate writes, and the safetensors path legitimately writes files larger than 2 GiB
# (vLLM's venv wheels on first use, and large-model shards pulled into the HF cache). Measured with stubs at a
# 262,144-byte cap: a gate that writes its own 5,000,000-byte file keeps it whole (5,000,000 B, rc 0), a runaway
# writer stops at exactly 262,144 B, and the gate's own rc passes through (0 and 42 both observed). A one-second
# watchdog still kills the run's process group if anything grows the file past the cap another way. GATES_OUT_CAP is
# in bytes; the default 2 GiB is far above any real run (a full-level gate writes a few MB).
# bash's ulimit -f counts 1024-byte blocks (POSIX would say 512, which is why /1024 and not /512).
step "gates LEVEL=$level"
GATES_OUT_CAP=${GATES_OUT_CAP:-$((2 * 1024 * 1024 * 1024))}
# `ulimit -f` takes 1024-byte blocks, so the kernel's limit is the cap ROUNDED DOWN to a block: with a cap that is not a
# multiple of 1024 the log stops at GATES_OUT_CAP_EFF, which is below GATES_OUT_CAP, and the "reached its cap" line below
# would never fire (review, coderabbit on this PR). One variable, used by the limit, the watchdog and both diagnostics.
GATES_OUT_CAP_EFF=$(( (GATES_OUT_CAP / 1024) * 1024 ))
# FORCE=1 reruns the gates, but a stale verdict left by an earlier run would still be copied into out/ if this run
# dies before writing its own, so drop the previous ones first.
rm -f "$bench"/gates.json "$bench"/gates_*.log "$out"/gates.json "$out"/gates_*.log "$out"/gates_cap.killed
# The cap needs `setsid` and `ulimit -f`, which are POSIX. On Windows (git-bash, where the installation-and-resources job
# runs `unittest discover`) `setsid` is absent and `ulimit -f` is inert, so the launch takes the uncapped branch and SAYS SO
# in gates_cap.log: a cap that silently did nothing is the failure this whole change exists to prevent. The watchdog below
# still runs there, so a runaway is killed even though nothing bounds the write in the kernel.
GATES_OUT_CAP_WHY=""
case "$(uname -s 2>/dev/null || echo unknown)" in
  MINGW*|MSYS*|CYGWIN*|Windows_NT) GATES_OUT_CAP_WHY="this platform is not POSIX (no setsid/ulimit -f)" ;;
  *) command -v setsid >/dev/null 2>&1 || GATES_OUT_CAP_WHY="setsid is not on PATH" ;;
esac
if [ -n "$GATES_OUT_CAP_WHY" ]; then
  echo "== gates.out is UNBOUNDED in this run: $GATES_OUT_CAP_WHY, so neither RLIMIT_FSIZE nor the pipe cap can apply; the \
one-second watchdog is the only guard and it kills the process group past $GATES_OUT_CAP_EFF bytes" | tee -a "$out/gates_cap.log"
  ( env FORCE=1 LEVEL=$level "$B/gates.sh" "$pkg" "$url" "$gguf" "$bench" "$LLAMA_PORT" > "$out/gates.out" 2>&1 ) &
  gate_pid=$!
else
setsid bash -c '
  cap_blocks=$1; log=$2; shift 2
  ulimit -c 0                                  # no core dumps from the gate run either
  "$@" 2>&1 | ( ulimit -f "$cap_blocks" || exit 1; ulimit -c 0; exec cat > "$log" )
  exit ${PIPESTATUS[0]}                        # the GATE status, not the catcher status (no apostrophes: these
                                               # words live inside a single-quoted bash -c, and one closes it)
' _ "$(( GATES_OUT_CAP_EFF / 1024 ))" "$out/gates.out" \
  env FORCE=1 LEVEL=$level "$B/gates.sh" "$pkg" "$url" "$gguf" "$bench" "$LLAMA_PORT" &
gate_pid=$!
fi
(
  while kill -0 "$gate_pid" 2>/dev/null; do
    sleep 1
    sz=$(stat -c %s "$out/gates.out" 2>/dev/null || echo 0)
    if [ "${sz:-0}" -gt "$GATES_OUT_CAP_EFF" ]; then
      kill -TERM -"$gate_pid" 2>/dev/null
      sleep 2
      kill -KILL -"$gate_pid" 2>/dev/null
      : > "$out/gates_cap.killed"
      break
    fi
  done
) &
cap_pid=$!
wait "$gate_pid"; rc=$?
kill "$cap_pid" 2>/dev/null; wait "$cap_pid" 2>/dev/null
sz=$(stat -c %s "$out/gates.out" 2>/dev/null || echo 0)
if [ -f "$out/gates_cap.killed" ]; then
  echo "== gates.out passed its $GATES_OUT_CAP_EFF byte cap (${sz} B; GATES_OUT_CAP=$GATES_OUT_CAP, rounded down to \
1024-byte blocks for RLIMIT_FSIZE), so the watchdog stopped the gate run (rc=$rc); the cap is GATES_OUT_CAP, not a gate \
failure" | tee -a "$out/gates_cap.log"
elif [ "${sz:-0}" -ge "$GATES_OUT_CAP_EFF" ]; then
  # reached (and stopped by RLIMIT_FSIZE) but the watchdog never had to fire: report the size, not a stop we
  # cannot attribute
  echo "== gates.out reached its $GATES_OUT_CAP_EFF byte cap (${sz} B; GATES_OUT_CAP=$GATES_OUT_CAP, rounded down to \
1024-byte blocks for RLIMIT_FSIZE) and the run ended (rc=$rc); the cap is GATES_OUT_CAP, not a gate failure" \
    | tee -a "$out/gates_cap.log"
fi
cp "$bench"/gates.json "$bench"/gates_*.log "$out/" 2>/dev/null

# 7. One summary for the workflow's table
# (runner, device, SDK and programs measured: the evidence pull_devlab.py records for the gates)
python3 - "$repo" "$slug" "$level" "$rc" $(( $(date +%s) - t0 )) "$out" "$B" "$pkg" <<'EOF'
import json, os, re, sys
repo, slug, level, rc, secs, out, B, pkg = sys.argv[1:]
g = json.load(open(os.path.join(out, "gates.json"))) if os.path.exists(os.path.join(out, "gates.json")) else {}
s = {"repo": repo, "slug": slug, "level": level, "verdict": g.get("verdict", "ERROR"), "seconds": int(secs),
     "gates_seconds": g.get("seconds"), "gates": {n: {"pass": x["pass"], "seconds": x["seconds"]} for n, x in g.get("gates", {}).items()}}
m = re.match(r"ephemeral-devlab-(.+?)-\d+$", os.environ.get("RUNNER_NAME", ""))
s["runner"] = m.group(1).upper() if m else os.environ.get("RUNNER_NAME") or os.uname().nodename
sys.path[:0] = [B, os.path.join(B, "card")]
try:
    from machine_info import detect_device, hrx_loom_identity
    s["device"], s["hrx_loom"] = detect_device(), hrx_loom_identity()
    from card_lib import programs_sha256
    s["programs_sha256"] = programs_sha256(pkg)
except Exception as e:  # noqa: BLE001  (evidence only: never fail the summary)
    print(f"summary: no device/SDK/programs evidence: {e}")
json.dump(s, open(os.path.join(out, "summary.json"), "w"), indent=1)
print("NIGHTLY", s["verdict"], slug, f"level={level} {secs}s", {n: "PASS" if x["pass"] else "FAIL" for n, x in s["gates"].items()})
EOF
exit $rc
