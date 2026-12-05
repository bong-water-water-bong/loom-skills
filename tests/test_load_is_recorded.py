"""Every row a card quotes must say what the box was doing while it was measured.

strixhalo is shared: the NPU lane and other agents take the same box, and the roofline work showed a co-tenant
lane moves decode by several percent. A row whose load was never recorded cannot be defended later, so the
recording is enforced here at the four places it has to exist rather than trusted to survive a refactor.
"""
import os
import re
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
S = os.path.join(HERE, "..", "skills", "loom-benchmark", "scripts")


def src(*parts):
    with open(os.path.join(S, *parts), encoding="utf-8") as f:
        return f.read()


class LoadIsRecorded(unittest.TestCase):
    def test_perf_records_load_at_both_ends(self):
        t = src("perf.py")
        self.assertIn("import os", t)
        self.assertRegex(t, r"load1_start[\"']?\s*:\s*round\(os\.getloadavg\(\)\[0\], 2\)")
        self.assertIn('out["load1_end"]', t)
        self.assertIn('"cores": os.cpu_count()', t)
        # the end must be stamped before the row is printed, or the printed row is the one without it
        self.assertLess(t.index('out["load1_end"]'), t.index("print(json.dumps(out))"))

    def test_c4_records_load(self):
        t = src("c4_steady.py")
        self.assertIn("os.getloadavg()", t)
        self.assertIn('"load1"', t)
        self.assertIn('"cores": os.cpu_count()', t)

    def test_the_session_carries_the_busiest_moment(self):
        t = src("card", "make_info.py")
        self.assertIn('session["load"]', t)
        block = t[t.index('session["load"]'):]
        block = block[:block.index("}") + 1]
        self.assertIn("max(", block, "the load must be the max over rows: averaging contention away hides it")
        for key in ("cores", "start", "end"):
            self.assertIn(f'"{key}"', block)

    def test_the_card_says_it(self):
        t = src("card", "render_card.py")
        for needle in ("Box load:", "are a floor rather", "effectively idle"):
            self.assertTrue(needle in t, f"render_card.py no longer says {needle!r}")


if __name__ == "__main__":
    unittest.main()
