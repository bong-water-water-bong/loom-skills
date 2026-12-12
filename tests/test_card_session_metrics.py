"""A performance session with no `metrics` key measures nothing; it must not abort the card read (BACKLOG 12-11).

The sweep (`skills/loom-fleet/scripts/org_status.py` → `card_lib.metric_applies` → `over_context`) died with
`KeyError: 'metrics'` on such a session, so one old card took a whole org with it.
"""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "skills/loom-benchmark/scripts/card"))
import card_lib  # noqa: E402
import render_card  # noqa: E402

FIXTURE = ROOT / "skills/loom-benchmark/scripts/card/test/r9700_two/expected/info.json"
GPU = "strix-halo"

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


class CardRenderSessionMetrics(unittest.TestCase):
    """The layer above card_lib: the card that carries an unmeasured session is the card that gets rendered.

    Two traps this fixture makes explicit, because getting either wrong produces no raise and reads as a pass:
    sessions live at devices[gpu]["performance"]["sessions"] (report_gpu reads gpu_view(info, g)), and the session's
    source must belong to the GPU being rendered or the session is filtered out before the loop.
    """

    def _sessions(self, *sessions, baselines=None):
        card = json.loads(FIXTURE.read_text())
        perf = card["devices"][GPU].setdefault("performance", {})
        perf.setdefault("baseline", {"name": "llama.cpp", "version": "b1", "args": []})
        perf["sessions"] = list(sessions)
        if baselines is not None:
            perf["baselines"] = baselines
        return card

    def _source(self):
        return next(iter(json.loads(FIXTURE.read_text())["sources"]))

    def test_a_performance_session_with_no_metrics_does_not_kill_the_renderer(self):
        src = self._source()
        card = self._sessions(
            {"source": src, "date": "2026-12-11", "metrics": {"decode": {"loom": 100.0, "baseline": 90.0}}},
            {"source": src, "date": "2026-12-11", "over_context": {"decode_32k": 40000}},   # perf.py's refusal shape
        )
        L = []
        render_card.report_gpu(L, card, {}, GPU, None, "##", True)
        text = "\n".join(L)
        self.assertIn("No metrics recorded", text)                 # named as unmeasured, not invented
        self.assertIn("| Loom | — | 100.0 |", text)                # the measured session still renders its rows

    def test_a_baseline_session_with_no_metrics_does_not_kill_the_renderer(self):
        src = self._source()
        card = self._sessions(
            {"source": src, "date": "2026-12-11", "metrics": {"decode": {"loom": 1.0}}},
            baselines={"amdgpu": {"session": {"source": src, "date": "2026-12-11"},
                                  "baseline": {"name": "llama.cpp", "version": "b1", "args": []}}},
        )
        L = []
        render_card.report_gpu(L, card, {}, GPU, None, "##", True)
        self.assertTrue(any("Session 1" in x for x in L))


if __name__ == "__main__":
    unittest.main()
