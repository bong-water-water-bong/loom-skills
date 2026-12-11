# Copyright 2026 bong-water-water-bong
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The gate's Loom listener lookup must not depend on `ss` (BACKLOG line 14, engine#4087).

`_lib.sh` used `ss -ltnpH` to find the loom-serve pid. The strixhalo image has no iproute2 (`ss: command not
found`), so `loom_down` returned 0 without killing anything, `loom_up` then had no argv and returned 0 too: the
spec gate "restarted" nothing, and the deferred llama.cpp fill ran beside a live Loom server. On the 30B Coder
package that left the Loom child dead when the gates resumed (agent/compare/sampling: connection refused) -- see
the BACKLOG line 14 write-up. This test pins the fallback: a failing `ss` must fall through to netstat/lsof.
"""
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIB = ROOT / "skills" / "loom-benchmark" / "scripts" / "_lib.sh"


def function_source(name):
    """A shell function's body, from the source of truth in _lib.sh."""
    lines = LIB.read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(name + "() {"))
    end = next(i for i in range(start + 1, len(lines)) if lines[i] == "}")
    return "\n".join(lines[start:end + 1])


@unittest.skipIf(os.name == "nt", "the listener fallbacks are Linux shell (Windows uses its own loom_down branch)")
class ListenerPid(unittest.TestCase):
    def run_lookup(self, ss_output, netstat_output, lsof_output, port=34567):
        with tempfile.TemporaryDirectory() as d:
            bindir = Path(d) / "bin"
            bindir.mkdir()
            for name, out in (("ss", ss_output), ("netstat", netstat_output), ("lsof", lsof_output)):
                p = bindir / name
                p.write_text("#!/bin/sh\n" + out + "\n", encoding="utf-8")
                p.chmod(0o755)
            script = function_source("listener_pid") + f"\nlistener_pid {port}\n"
            env = dict(os.environ, PATH=os.pathsep.join((str(bindir), os.environ["PATH"])))
            return subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=env, timeout=30).stdout.strip()

    def test_failing_ss_falls_through_to_netstat(self):
        # `ss` exists (so command -v succeeds) but produces nothing; netstat has the listener.
        got = self.run_lookup("exit 1", 'echo "tcp 0 0 127.0.0.1:34567 0.0.0.0:* LISTEN 424242/loom-serve"', "exit 1")
        self.assertEqual(got, "424242")

    def test_netstat_empty_falls_through_to_lsof(self):
        got = self.run_lookup("exit 1", "exit 0", "echo 424243")
        self.assertEqual(got, "424243")

    def test_no_listener_is_empty_not_junk(self):
        got = self.run_lookup("exit 1", "exit 0", "exit 1")
        self.assertEqual(got, "")

    def test_a_non_numeric_fallback_is_discarded(self):
        # lsof without -t prints a table; a pid must still be numeric (or empty) so loom_down never probes /proc/junk.
        got = self.run_lookup("exit 1", "exit 0", 'echo "COMMAND PID USER FD TYPE DEVICE SIZE/OFF NODE NAME"')
        self.assertEqual(got, "")
    def test_is_loom_entry_rejects_a_directory_named_loom_serve(self):
        # python -m http.server ... --directory /tmp/loom-serve-reports is NOT a Loom server.
        with tempfile.TemporaryDirectory() as d:
            proc = Path(d) / "proc"; (proc / "100").mkdir(parents=True)
            (proc / "100" / "comm").write_text("python3\n")
            (proc / "100" / "cmdline").write_bytes(
                b"python3\0-m\0http.server\034567\0--directory\0/tmp/loom-serve-reports\0")
            script = function_source("is_loom_entry") + "\nis_loom_entry 100\n"
            env = dict(os.environ, PROC_ROOT=str(proc))
            r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=env, timeout=30)
            self.assertNotEqual(r.returncode, 0)

    def test_is_loom_entry_accepts_native_and_wrapper(self):
        with tempfile.TemporaryDirectory() as d:
            proc = Path(d) / "proc"
            for pid, comm, cmd in (("101", "loom-serve", b"/opt/loom/loom-serve\0--model\0m\0"),
                                   ("102", "python3", b"python3\0/opt/loom/loom-serve\0--model\0m\0")):
                (proc / pid).mkdir(parents=True)
                (proc / pid / "comm").write_text(comm + "\n")
                (proc / pid / "cmdline").write_bytes(cmd)
            script = function_source("is_loom_entry") + "\nis_loom_entry 101 && is_loom_entry 102\n"
            env = dict(os.environ, PROC_ROOT=str(proc))
            r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=env, timeout=30)
            self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    unittest.main()
