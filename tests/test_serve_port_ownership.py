"""Who owns a TCP port: one implementation for the kit, and every caller sources it.

`scripts/port_owner.sh` exists because the kit asked this question in four places and got it wrong in three. serve.sh,
loom-benchmark's llamacpp_server.sh and loom-demo-ui's start_ui.sh each carried

    listeners() { if command -v ss; then ss …; else netstat -ano -p tcp | grep LISTENING …; fi; }

i.e. "no ss means Windows". The strixhalo image ships no iproute2, so the Windows branch ran on Linux and matched nothing while
the port was demonstrably listening: measured 2026-12-12 with `python3 -m http.server` on :8803 — `netstat -ltnp` showed the row,
that `listeners()` returned empty. loom-benchmark's `_lib.sh` had its own copy (`listener_pid`, #20) for the same reason.

These tests run the SHIPPED helper against a stub `netstat` in each dialect, pin that it agrees with `_lib.sh`, and pin that the
three callers source the helper instead of carrying a copy again.
"""
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HELPER = ROOT / 'scripts/port_owner.sh'
LIB = ROOT / 'skills/loom-benchmark/scripts/_lib.sh'
CALLERS = [
    ROOT / 'skills/loom-setup/scripts/serve.sh',
    ROOT / 'skills/loom-benchmark/scripts/llamacpp_server.sh',
    ROOT / 'skills/loom-demo-ui/start_ui.sh',
]

PORT = 48196
PID = 4242
LINUX_ROW = 'tcp        0      0 127.0.0.1:{port}      0.0.0.0:*               LISTEN      {pid}/python3     \n'
WINDOWS_ROW = '  TCP    127.0.0.1:{port}     0.0.0.0:0              LISTENING       {pid}\r\n'


def function_body(text, name):
    """`name`'s definition, sliced out of a script by name (the technique serve.sh's own step test already uses)."""
    start = text.index('%s() {' % name)
    end = text.index('\n}\n', start) + 3
    return text[start:end]


class Harness:
    def __init__(self, case):
        self.case = case

    def run(self, netstat_body, snippet):
        temp = tempfile.mkdtemp(prefix='port-owner-')
        self.case.addCleanup(shutil.rmtree, temp, ignore_errors=True)
        bindir = Path(temp, 'bin')
        bindir.mkdir()
        netstat = bindir / 'netstat'
        netstat.write_text('#!/bin/sh\n' + netstat_body, encoding='utf-8')
        netstat.chmod(0o755)
        # A PATH holding only what the helper needs, so "ss is absent" is deterministic on a machine that has ss.
        for tool in ('tr', 'grep', 'cat', 'awk', 'head', 'cut', 'sed', 'wc'):
            real = shutil.which(tool)
            if real:
                (bindir / tool).symlink_to(real)
        script = Path(temp, 'probe.sh')
        script.write_text('#!/bin/bash\nset -u\nport=%d\n. %s\n%s\n' % (PORT, HELPER, snippet), encoding='utf-8')
        script.chmod(0o755)
        return subprocess.run([shutil.which('bash'), str(script)], capture_output=True, text=True, timeout=60,
                              env=dict(os.environ, PATH=str(bindir)))


class HelperDialects(unittest.TestCase):
    def setUp(self):
        if os.name != 'posix' or not shutil.which('bash'):
            self.skipTest('POSIX shell fixture')
        self.h = Harness(self)

    def test_linux_netstat_dialect_is_recognised(self):
        """The reported failure: no ss, Linux netstat, a listener that IS ours."""
        linux = 'if [ "$1" = "-ltnp" ]; then printf %s; exit 0; fi; exit 1\n' % (
            "'" + LINUX_ROW.format(port=PORT, pid=PID) + "'")
        out = self.h.run(linux, 'echo "pid=$(port_pid %d)"\necho "rows=$(port_listeners %d | wc -l)"' % (PORT, PORT))
        self.assertIn('pid=%d' % PID, out.stdout, 'port_pid finds the "<pid>/<name>" dialect')
        self.assertIn('rows=1', out.stdout, 'port_listeners returns the row')

    def test_windows_dialect_still_works(self):
        windows = ('if [ "$1" = "-ltnp" ]; then exit 1; fi; printf %s; exit 0\n'
                   % ("'" + WINDOWS_ROW.format(port=PORT, pid=PID) + "'"))
        out = self.h.run(windows, 'echo "pid=$(port_pid %d)"' % PORT)
        self.assertIn('pid=%d' % PID, out.stdout, 'the Windows dialect (LISTENING, pid last) still resolves')

    def test_no_listener_is_empty_not_a_guess(self):
        out = self.h.run('exit 1\n', 'echo "pid=[$(port_pid %d)]"' % PORT)
        self.assertIn('pid=[]', out.stdout)

    def test_a_foreign_pid_is_not_ours(self):
        linux = 'if [ "$1" = "-ltnp" ]; then printf %s; exit 0; fi; exit 1\n' % (
            "'" + LINUX_ROW.format(port=PORT, pid=PID) + "'")
        out = self.h.run(linux, 'p=$(port_pid %d); [ "$p" = "%d" ] && echo OTHER || echo ok' % (PORT, PID + 1))
        self.assertIn('ok', out.stdout)


class AgreesWithTheKitLib(unittest.TestCase):
    """`_lib.sh` keeps its own listener_pid() (#20); the two must never disagree about the same port."""

    def setUp(self):
        if os.name != 'posix' or not shutil.which('bash'):
            self.skipTest('POSIX shell fixture')
        self.h = Harness(self)

    def test_same_pid_on_the_linux_dialect(self):
        linux = 'if [ "$1" = "-ltnp" ]; then printf %s; exit 0; fi; exit 1\n' % (
            "'" + LINUX_ROW.format(port=PORT, pid=PID) + "'")
        lib_body = function_body(LIB.read_text(encoding='utf-8'), 'listener_pid')
        out = self.h.run(linux, '%s\necho "lib=$(listener_pid %d)"\necho "kit=$(port_pid %d)"' % (lib_body, PORT, PORT))
        self.assertIn('lib=%d' % PID, out.stdout)
        self.assertIn('kit=%d' % PID, out.stdout)

    def test_neither_claims_a_port_nobody_listens_on(self):
        lib_body = function_body(LIB.read_text(encoding='utf-8'), 'listener_pid')
        out = self.h.run('exit 1\n', '%s\necho "lib=[$(listener_pid %d)]"\necho "kit=[$(port_pid %d)]"' % (lib_body, PORT, PORT))
        self.assertIn('lib=[]', out.stdout)
        self.assertIn('kit=[]', out.stdout)


class CallersSourceTheHelper(unittest.TestCase):
    """The drift this change exists to stop: a caller that carries its own copy of the dialect probe again."""

    def test_every_caller_sources_port_owner(self):
        for path in CALLERS:
            text = path.read_text(encoding='utf-8')
            self.assertIn('scripts/port_owner.sh', text, f'{path.relative_to(ROOT)} must source the shared helper')
            self.assertNotRegex(text, r'netstat -ano -p tcp[^\n]*LISTENING[^\n]*grep ":\$port "',
                                f'{path.relative_to(ROOT)} must not carry its own dialect probe again')
            self.assertRegex(text, r'port_listeners|port_pid', f'{path.relative_to(ROOT)} must use the helper functions')

    def test_the_helper_defines_both_entry_points(self):
        text = HELPER.read_text(encoding='utf-8')
        for name in ('port_listeners', 'port_pid'):
            self.assertIn('%s() {' % name, text, f'{name} is part of the helper\'s contract')


if __name__ == '__main__':
    unittest.main()
