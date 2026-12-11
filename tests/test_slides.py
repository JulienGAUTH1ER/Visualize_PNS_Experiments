"""Deck built from a fictitious outline (no participant data)."""
import os
import tempfile
import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pptx import Presentation

from pns_glm.slides import build_deck

OUTLINE = """
deck: {title: Test deck, footer: fictitious example, output: out/test.pptx}
slides:
  - {type: title, title: Title, subtitle: Sub, date: today}
  - {type: section, number: 1, title: Part one}
  - {type: stats, title: Numbers, items: [{value: "1.0", label: a}, {value: "2", label: b, accent: true}], bullets: [x]}
  - {type: bullets, title: Text, bullets: [one, [sub one], "**bold** two"], image: fig.png, caption: cap, notes: hello}
  - {type: image, title: Figure, image: fig.png, caption: cap, bullets: [under]}
  - {type: table, title: Table, rows: [[A, B], [x, "1"], [y, "2"]], highlight: [1], note: n}
  - {type: bars, title: Bars, categories: [u, v], series: {s1: [1, 0], s2: [2, 3]}, stacked: true, bullets: [c]}
  - {type: bars, title: Columns, categories: [u, v], series: {s1: [0.5, 0.7]}, number_format: "0.00"}
  - {type: bullets, title: Skipped, skip: true}
  - {type: closing, title: End, bullets: [bye]}
"""


class TestSlides(unittest.TestCase):
    def test_build(self):
        with tempfile.TemporaryDirectory() as d:
            fig, ax = plt.subplots(figsize=(4, 3))
            ax.plot([0, 1], [0, 1])
            fig.savefig(os.path.join(d, "fig.png"))
            plt.close(fig)
            p = os.path.join(d, "outline.yaml")
            with open(p, "w", encoding="utf-8") as f:
                f.write(OUTLINE)
            out = build_deck(p)
            self.assertTrue(out.endswith("test.pptx"))
            prs = Presentation(out)
            self.assertEqual(len(prs.slides), 9)                       # the skipped slide is left out
            self.assertEqual(prs.slides[3].notes_slide.notes_text_frame.text, "hello")
            texts = [sh.text_frame.text for sh in prs.slides[3].shapes if sh.has_text_frame]
            self.assertTrue(any("bold two" in t for t in texts))

    def test_errors(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "o.yaml")
            for body, msg in [("slides: [{type: nope, title: t}]", "unknown type"),
                              ("slides: [{type: image, title: t, image: missing.png}]", "figure not found"),
                              ("slides: [{type: table}]", "missing field")]:
                with open(p, "w", encoding="utf-8") as f:
                    f.write(body)
                with self.assertRaises((ValueError, FileNotFoundError)) as cm:
                    build_deck(p)
                self.assertIn(msg, str(cm.exception))


if __name__ == "__main__":
    unittest.main()
