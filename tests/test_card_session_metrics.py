"""A performance session with no `metrics` key measures nothing; it must not abort the card read (BACKLOG 12-11).

The sweep (`skills/loom-fleet/scripts/org_status.py` → `card_lib.metric_applies` → `over_context`) died with
`KeyError: 'metrics'` on such a session, so one old card took a whole org with it.
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "skills/loom-benchmark/scripts/card"))
import card_lib  # noqa: E402

NATIVE = 32768
# session 0 is the refused-before-any-row shape (`over_context`, no `metrics`); session 1 measured one row
INFO = {"performance": {"sessions": [{"over_context": {"decode_32k": 40000}},
                                     {"metrics": {"decode": {"loom": 41.2}}}]}}


class CardSessionMetrics(unittest.TestCase):
    def test_over_context_reads_a_session_with_no_metrics(self):
        self.assertEqual(card_lib.over_context(INFO, NATIVE), {"decode_32k"})

    def test_over_context_still_exempts_a_measured_row(self):
        self.assertEqual(card_lib.over_context({"performance": {"sessions": [
            {"over_context": {"decode_32k": 40000}, "metrics": {"decode_32k": {"loom": 12.0}}}]}}, NATIVE), set())

    def test_beyond_context_reads_a_session_with_no_metrics(self):
        self.assertTrue(card_lib.beyond_context(INFO, "decode_32k", 16384, NATIVE))
        self.assertFalse(card_lib.beyond_context(INFO, "decode", 16384, NATIVE))

    def test_card_metrics_skips_a_session_with_no_metrics(self):
        self.assertEqual(list(card_lib.card_metrics(INFO)), ["decode"])

    def test_no_metrics_anywhere_is_empty_not_an_error(self):
        empty = {"performance": {"sessions": [{}, {"over_context": {"decode_32k": 40000}}]}}
        self.assertEqual(card_lib.card_metrics(empty), {})
        self.assertEqual(card_lib.over_context(empty, NATIVE), {"decode_32k"})


if __name__ == "__main__":
    unittest.main()
