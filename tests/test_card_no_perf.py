"""A card with no performance session: no table of dashes, and no measurement source named (engine#3756).

`info.json` with gate evidence and no `devices.<gpu>.performance.sessions` describes a package nothing has measured.
The card may say so, but it may not render the comparison table (every cell a dash) with the methodology line
"Measured on AMD DevLab Dispatch ... runners (`devlab-perf` jobs)": that names a measurement source the card does
not have. Gate evidence may still name the DevLab run that produced the gates.

The golden fixtures: flint is a one-GPU card rendered in the single-GPU layout, r9700_two a two-GPU one (Strix Halo
and the R9700) whose package is the r9700 fixture's (test/check.sh builds it the same way).
"""
import json
import os
import shutil
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
CARD = os.path.join(ROOT, "skills", "loom-benchmark", "scripts", "card")
sys.path.insert(0, CARD)
import render_card as R  # noqa: E402

TEST = os.path.join(CARD, "test")
TABLE = "| metric | llama.cpp | Loom |"
NO_PERF = "no performance measurement has been made"


def card_dir(tmp, expected, pkg, without, name="pkg"):
    """A package dir: the `pkg` fixture's files plus the `expected` fixture's info.json minus `without` devices' performance."""
    d = os.path.join(tmp, name)
    shutil.copytree(os.path.join(TEST, pkg, "pkg"), d)
    with open(os.path.join(TEST, expected, "expected", "info.json"), encoding="utf-8") as f:
        info = json.load(f)
    for g in without:
        info["devices"][g].pop("performance", None)
    with open(os.path.join(d, "info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1, sort_keys=True)
    return d


def perf_section(text):
    """The performance section of a rendered card, up to the next level-2 heading."""
    return text.split("\n## Performance", 1)[1].split("\n## ", 1)[0] if "\n## Performance" in text else ""


class NoPerformance(unittest.TestCase):
    def test_one_gpu_without_a_session_states_that_and_names_no_source(self):
        with tempfile.TemporaryDirectory() as t:
            text = R.render(card_dir(t, "flint", "flint", ["strix-halo"]))
        self.assertNotIn(TABLE, text)
        self.assertNotIn("## Performance vs", text)
        self.assertIn("## Performance\n", text)
        self.assertIn(NO_PERF, perf_section(text))
        for claim in ("DevLab", "devlab-perf", "runners differ between sessions", "named machine", "Measured"):
            self.assertNotIn(claim, perf_section(text))
        self.assertIn("## Correctness", text)   # the gate evidence the card does have stays

    def test_every_gpu_without_a_session_says_so_in_its_own_section(self):
        with tempfile.TemporaryDirectory() as t:
            text = R.render(card_dir(t, "r9700_two", "r9700", ["strix-halo", "radeon-r9700"]))
        self.assertNotIn(TABLE, text)
        self.assertNotIn("## Performance vs", text)
        self.assertNotIn("DevLab", perf_section(text))
        self.assertIn("### Strix Halo", text)          # each GPU keeps its own section
        self.assertIn("### Radeon AI PRO R9700", text)
        self.assertEqual(perf_section(text).count(NO_PERF), 2)

    def test_a_gpu_with_no_session_in_a_measured_section_names_no_source_for_it(self):
        with tempfile.TemporaryDirectory() as t:
            text = R.render(card_dir(t, "r9700_two", "r9700", ["strix-halo"]))
        section = perf_section(text)
        self.assertIn("## Performance vs llama.cpp", text)   # the R9700's session is a real comparison
        self.assertIn(TABLE, section)
        strix = section.split("### Strix Halo", 1)[1].split("### ", 1)[0]
        self.assertIn(NO_PERF, strix)
        self.assertNotIn("DevLab", strix)
        self.assertNotIn("| decode tok/s", strix)
        self.assertIn("### Radeon AI PRO R9700", section)
        self.assertIn("| decode tok/s", section.split("### Radeon AI PRO R9700", 1)[1])

    def test_the_report_does_not_name_a_source_either(self):
        with tempfile.TemporaryDirectory() as t:
            report = R.render_report(card_dir(t, "flint", "flint", ["strix-halo"]))
        self.assertIn(f"- No performance measurement has been made", report)
        self.assertNotIn("devlab-perf", report)
        self.assertNotIn("DevLab Dispatch", report.split("## Method", 1)[1].split("- Gates are", 1)[0])
        self.assertNotIn("- Baseline: llama.cpp", report)
        self.assertIn("- Gates are loom-benchmark's", report)

    def test_a_card_with_a_session_is_unchanged(self):
        with tempfile.TemporaryDirectory() as t:
            text = R.render(card_dir(t, "flint", "flint", []))
        self.assertIn("## Performance vs llama.cpp", text)
        self.assertIn(TABLE, perf_section(text))
        self.assertIn("devlab-perf", perf_section(text))


if __name__ == "__main__":
    unittest.main()
