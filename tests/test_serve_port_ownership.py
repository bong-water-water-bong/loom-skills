"""serve.sh must recognise its own server on EVERY netstat dialect, not just the one it assumed.

Backlog bug (gufo, 12-11): strixhalo has **no `ss`** and a **Linux `netstat`**. `listeners()` treated "no ss" as Windows and
ran `netstat -ano -p tcp | grep LISTENING`, which on Linux returns nothing for a real listener (Linux says `LISTEN`, and the row
ends `NNN/python3`). `owns_port()` then looked for a line ending ` NNN`, found none, and serve.sh exited 3 — "port N answered but
is not owned by pid P (stale server?)" — for a server it had started itself, with `/v1/status` reporting ready.

These tests run the shipped `listeners()` / `owns_port()` (sliced out of `serve.sh`, not re-typed) against a stub `netstat` for
each dialect, so the probe cannot regress to a platform guess.
"""
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'skills/loom-setup/scripts/serve.sh'

PORT = 48196
PID = 4242

# One row per dialect, exactly as each netstat prints it for a listener on $PORT owned by PID.
LINUX_ROW = ('tcp        0      0 127.0.0.1:{port}      0.0.0.0:*               LISTEN      {pid}/python3     \n')
WINDOWS_ROW = ('  TCP    127.0.0.1:{port}     0.0.0.0:0              LISTENING       {pid}\r\n')


def functions():
    """The shipped listener helpers, sliced out of serve.sh so the test cannot drift from the script."""
    text = SOURCE.read_text(encoding='utf-8')
    start = text.index('netstat_linux() {')
    end = text.index('if listeners >/dev/null', start)
    block = text[start:end]
    # the slice ends on the blank line before the first use; keep only the function definitions
    return block.rstrip()


class Harness:
    """Run a snippet with a PATH holding only the stubs a dialect needs."""

    def __init__(self, case):
        self.case = case

    def run(self, own_netstat, snippet):
        temp = tempfile.mkdtemp(prefix='serve-port-')
        self.case.addCleanup(shutil.rmtree, temp, ignore_errors=True)
        bindir = Path(temp, 'bin')
        bindir.mkdir()
        netstat = bindir / 'netstat'
        netstat.write_text('#!/bin/sh\n' + own_netstat, encoding='utf-8')
        netstat.chmod(0o755)
        # The helpers use only these, and a PATH holding nothing else is what makes "ss is absent" deterministic on a
        # machine that has `ss` installed (CI's ubuntu runner does, this box does not -- which is the bug's own condition).
        for tool in ('tr', 'grep', 'cat', 'printf'):
            real = shutil.which(tool)
            if real:
                (bindir / tool).symlink_to(real)
        script = Path(temp, 'probe.sh')
        script.write_text(
            '#!/bin/bash\nset -u\nport={port}\n{funcs}\n{snippet}\n'.format(port=PORT, funcs=functions(), snippet=snippet),
            encoding='utf-8')
        script.chmod(0o755)
        env = dict(os.environ, PATH=str(bindir))
        return subprocess.run([shutil.which('bash'), str(script)], capture_output=True, text=True, timeout=30, env=env)


class PortOwnership(unittest.TestCase):
    def setUp(self):
        if os.name != 'posix' or not shutil.which('bash'):
            self.skipTest('POSIX shell fixture')
        self.h = Harness(self)

    def test_linux_netstat_dialect_is_recognised(self):
        """The reported failure: no ss, Linux netstat, a listener that IS ours."""
        linux = 'if [ "$1" = "-ltnp" ]; then printf %s; exit 0; fi; exit 1\n' % (
            "'" + LINUX_ROW.format(port=PORT, pid=PID) + "'")
        out = self.h.run(linux, 'listeners; echo "---"; '
                                'if owns_port %d; then echo OWNED; else echo NOT-OWNED; fi' % PID)
        self.assertIn(':%d ' % PORT, out.stdout, 'listeners() must find the row on Linux netstat')
        self.assertIn('OWNED', out.stdout, 'owns_port() must accept the "<pid>/<name>" dialect')
        self.assertNotIn('NOT-OWNED', out.stdout)

    def test_linux_dialect_rejects_a_foreign_pid(self):
        linux = 'if [ "$1" = "-ltnp" ]; then printf %s; exit 0; fi; exit 1\n' % (
            "'" + LINUX_ROW.format(port=PORT, pid=PID) + "'")
        out = self.h.run(linux, 'if owns_port %d; then echo OWNED; else echo NOT-OWNED; fi' % (PID + 1))
        self.assertIn('NOT-OWNED', out.stdout, 'a different pid must not be accepted')

    def test_windows_dialect_still_works(self):
        """The dialect the old code assumed: `-ltnp` is refused, rows say LISTENING and end with the pid."""
        windows = ('if [ "$1" = "-ltnp" ]; then exit 1; fi; '
                   'printf %s; exit 0\n' % ("'" + WINDOWS_ROW.format(port=PORT, pid=PID) + "'"))
        out = self.h.run(windows, 'listeners; echo "---"; '
                                  'if owns_port %d; then echo OWNED; else echo NOT-OWNED; fi' % PID)
        self.assertIn('OWNED', out.stdout, 'the Windows branch must survive the dialect probe')

    def test_complete_absence_is_not_an_ownership_claim(self):
        """Neither dialect yields a row: own nothing, rather than defaulting to "yes"."""
        nothing = 'exit 1\n'
        out = self.h.run(nothing, 'if owns_port %d; then echo OWNED; else echo NOT-OWNED; fi' % PID)
        self.assertIn('NOT-OWNED', out.stdout)


class AgreesWithTheKitHelper(unittest.TestCase):
    """serve.sh's ownership test must agree with the kit's own `listener_pid()` (loom-benchmark/scripts/_lib.sh, merged in #20).

    Same root cause fixed twice in one repo is how two answers to "who owns this port" appear; this pins that the two agree on
    the same netstat output. `_lib.sh` cannot be sourced (it runs script-level code that needs `$url`), so the helper is sliced
    out of it by name -- the same technique used for the serve.sh step, for the same reason.
    """

    def setUp(self):
        if os.name != 'posix' or not shutil.which('bash'):
            self.skipTest('POSIX shell fixture')

    def run_both(self, netstat_body):
        import tempfile
        temp = tempfile.mkdtemp(prefix='port-agree-')
        self.addCleanup(shutil.rmtree, temp, ignore_errors=True)
        bindir = Path(temp, 'bin'); bindir.mkdir()
        (bindir / 'netstat').write_text('#!/bin/sh\n' + netstat_body, encoding='utf-8')
        (bindir / 'netstat').chmod(0o755)
        for tool in ('tr', 'grep', 'cat', 'awk', 'head', 'cut', 'sed'):
            real = shutil.which(tool)
            if real:
                (bindir / tool).symlink_to(real)
        lib = (ROOT / 'skills/loom-benchmark/scripts/_lib.sh').read_text(encoding='utf-8')
        i = lib.index('listener_pid() {')
        body = lib[i:lib.index('\n}\n', i) + 3]
        script = Path(temp, 'both.sh')
        script.write_text(
            '#!/bin/bash\nset -u\nport=%d\n%s\n%s\n'
            'echo "kit=$(listener_pid %d)"\n'
            'echo "serve=$(listeners | grep -q \" %d/\" && echo %d || echo none)"\n'
            % (PORT, functions(), body, PORT, PID, PID),
            encoding='utf-8')
        script.chmod(0o755)
        out = subprocess.run([shutil.which('bash'), str(script)], capture_output=True, text=True, timeout=60,
                             env=dict(os.environ, PATH=str(bindir)))
        vals = dict(line.split('=', 1) for line in out.stdout.splitlines() if '=' in line)
        return vals

    def test_both_answer_the_same_pid_on_the_linux_dialect(self):
        linux = 'if [ "$1" = "-ltnp" ]; then printf %s; exit 0; fi; exit 1\n' % (
            "'" + LINUX_ROW.format(port=PORT, pid=PID) + "'")
        vals = self.run_both(linux)
        self.assertEqual(vals.get('kit'), str(PID), 'the kit helper finds the listener')
        self.assertEqual(vals.get('serve'), str(PID), 'serve.sh agrees with it')

    def test_both_answer_nothing_when_there_is_no_listener(self):
        vals = self.run_both('exit 1\n')
        self.assertIn(vals.get('kit'), ('', '0'), 'the kit helper finds nothing')
        self.assertEqual(vals.get('serve'), 'none', 'and serve.sh does not claim the port')


class ScriptShape(unittest.TestCase):
    """Source-level pins: the probe must be by dialect, and the failure it fixed must stay documented."""

    def test_probes_the_dialect_not_the_platform(self):
        text = SOURCE.read_text(encoding='utf-8')
        self.assertIn('have_netstat_linux', text, 'the dialect must be probed')
        self.assertNotIn('else netstat -ano -p tcp', text.split('listeners()')[1].split('\n')[0],
                         'listeners() must not fall back to Windows just because ss is missing')
        self.assertRegex(text, r'(?s)netstat -ltnp.*grep ":\$port "', 'the Linux dialect must be selected explicitly')


if __name__ == '__main__':
    unittest.main()
