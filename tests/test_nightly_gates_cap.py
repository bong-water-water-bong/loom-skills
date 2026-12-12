"""The gates.out cap (engine#4084): it bounds the LOG, not the gate run.

`nightly_gates.sh` step 6 runs `gates.sh` with its stdout going into `out/gates.out`. On 2026-12-09 a consumer that read the
file it was writing turned that into a feedback loop: 888 GB in 90 minutes, `/data` five minutes from ENOSPC.

The first cut put `RLIMIT_FSIZE` on the whole run. The limit is per process and inherited, so it also bounded every file the
gate itself writes — and the safetensors path writes files larger than any sane cap by design (vLLM's venv wheels on first
use, large shards pulled into the HF cache). A gate would have failed with SIGXFSZ and looked like a broken install.

The cap is a POSIX facility (`setsid` + `ulimit -f`). On Windows — where this repo's `installation-and-resources` job runs
`unittest discover` — the launcher takes an uncapped branch **and says so** in `gates_cap.log`; the behaviour tests here skip
there, and `test_the_launcher_states_why_it_cannot_cap` is what pins that branch on every platform.

These tests run the SHIPPED text of step 6 (sliced out of the script, not a copy) against stub gates, so a future edit that
moves the limit back onto the run fails here rather than on a cold runner.
"""
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / ".github" / "scripts" / "nightly_gates.sh"

SMALL_CAP = 256 * 1024  # bytes; the real default is 2 GiB
POSIX_ONLY = os.name == "nt"


def step6_block():
    """The shipped step-6 block, verbatim: from the cap default through the cap diagnostics.

    Sliced rather than re-typed, so the test cannot drift from the script it is asserting about.
    """
    text = SCRIPT.read_text(encoding="utf-8")
    start = text.index("GATES_OUT_CAP=${GATES_OUT_CAP:-")
    end = text.index('cp "$bench"/gates.json', start)
    return text[start:end].rstrip()


class _Harness(unittest.TestCase):
    """Run the shipped launcher around a stub `gates.sh`. No tests here, so a subclass can own the platform skip."""

    def setUp(self):
        self.bash = shutil.which("bash")
        if not self.bash:
            self.skipTest("bash unavailable")
        self.temp = tempfile.mkdtemp(prefix="gates-out-cap-")

    def tearDown(self):
        shutil.rmtree(self.temp, ignore_errors=True)

    def run_step6(self, gate_body, cap=SMALL_CAP):
        """(rc, gates.out bytes, the gate's own file size or None)."""
        gate = os.path.join(self.temp, "gates.sh")
        Path(gate).write_text("#!/bin/bash\n" + gate_body, encoding="utf-8")
        os.chmod(gate, 0o755)
        big = os.path.join(self.temp, "big.bin")
        out = os.path.join(self.temp, "gates.out")
        harness = os.path.join(self.temp, "harness.sh")
        Path(harness).write_text(
            "#!/bin/bash\n"
            "set -u\n"
            "step() { :; }\n"
            'level=quick; B=%s; pkg=p; url=u; gguf=g; bench=%s; LLAMA_PORT=1; out=%s\n'
            "%s\n"
            'wait "$gate_pid"; rc=$?\n'
            'echo "rc=$rc"\n' % (self.temp, self.temp, self.temp, step6_block()),
            encoding="utf-8",
        )
        os.chmod(harness, 0o755)
        env = dict(os.environ, GATES_OUT_CAP=str(cap))
        p = subprocess.run([self.bash, harness], capture_output=True, text=True, timeout=180, env=env)
        m = re.search(r"rc=(-?\d+)", p.stdout)
        rc = int(m.group(1)) if m else None
        size = os.path.getsize(out) if os.path.exists(out) else 0
        own = os.path.getsize(big) if os.path.exists(big) else None
        return rc, size, own


@unittest.skipIf(
    POSIX_ONLY,
    "the cap needs setsid + ulimit -f; on Windows the launcher takes its uncapped branch and states why in "
    "gates_cap.log, which test_the_launcher_states_why_it_cannot_cap asserts on every platform",
)
class GatesOutCapTests(_Harness):
    def test_clean_run_passes_its_status_through(self):
        rc, size, _ = self.run_step6('echo "GATES PASS"\n')
        self.assertEqual(rc, 0)
        self.assertLess(size, SMALL_CAP)
        self.assertIn(b"GATES PASS", Path(self.temp, "gates.out").read_bytes())

    def test_gate_failure_status_passes_through(self):
        rc, _, _ = self.run_step6('echo "GATES FAIL"\nexit 42\n')
        self.assertEqual(rc, 42, "a gate's own status must be the run's status (PIPESTATUS, not the catcher's)")

    def test_gate_may_write_its_own_files_past_the_cap(self):
        """The review's blocker: a >cap file the GATE writes is not the log and must not be truncated."""
        rc, size, own = self.run_step6(
            'head -c 5000000 /dev/zero > "%s/big.bin"\necho "GATES PASS"\n' % self.temp
        )
        self.assertEqual(rc, 0)
        self.assertLess(size, SMALL_CAP)
        self.assertEqual(own, 5000000, "the cap must not reach a file the gate writes itself")

    def test_unbounded_writer_stops_at_the_cap(self):
        rc, size, _ = self.run_step6('exec /usr/bin/yes "== agent OK"\n')
        self.assertEqual(size, SMALL_CAP, "the log must stop exactly at the cap")
        self.assertNotEqual(rc, 0, "a capped runaway is not success")

    def test_a_cap_off_the_block_boundary_still_reports_the_cap_stop(self):
        """`ulimit -f` takes 1024-byte blocks, so the kernel limit rounds DOWN; the diagnostic must not miss it."""
        cap = 1500000                      # not a multiple of 1024 -> effective limit 1499136
        rc, size, _ = self.run_step6('exec /usr/bin/yes "== agent OK"\n', cap=cap)
        self.assertEqual(size, (cap // 1024) * 1024)
        self.assertLess(size, cap, "the effective limit is the cap rounded down")
        log = Path(self.temp, "gates_cap.log")
        self.assertTrue(log.exists(), "a run stopped at the rounded cap must still leave gates_cap.log")
        text = log.read_text(encoding="utf-8")
        self.assertIn(str((cap // 1024) * 1024), text, "the diagnostic names the effective limit")
        self.assertIn(str(cap), text, "and the configured cap beside it")


class PlatformStatementTests(unittest.TestCase):
    """Every platform: the launcher must be able to SAY it cannot cap, rather than pretend it did."""

    def test_the_launcher_states_why_it_cannot_cap(self):
        text = SCRIPT.read_text(encoding="utf-8")
        self.assertIn("GATES_OUT_CAP_WHY", text, "the launcher needs one variable naming why the cap cannot apply")
        self.assertRegex(
            text,
            r"MINGW\*\|MSYS\*\|CYGWIN\*",
            "Windows must be recognised explicitly -- this is the installation-and-resources job's platform",
        )
        self.assertIn("UNBOUNDED in this run", text, "the uncapped branch must say so in its own log line")
        self.assertIn(
            'tee -a "$out/gates_cap.log"',
            text,
            "and it must land in gates_cap.log, where a reader already looks for cap events",
        )


if __name__ == "__main__":
    unittest.main()
