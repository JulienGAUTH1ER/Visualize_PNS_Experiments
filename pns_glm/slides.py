"""PowerPoint deck from a YAML outline (`python -m pns_glm.cli slides <outline.yaml>`).

The outline holds the text and the choice of figures; this module only does the layout, so the deck is edited by
editing the outline and rebuilding. Changes made directly in PowerPoint are lost at the next build.

Outline:

    deck:
      title: Deck title                      # file properties
      footer: Short footer text              # bottom left of every content slide
      output: outputs/slides/deck.pptx       # relative to the outline's folder unless absolute
    slides:
      - type: title | section | bullets | image | table | stats | bars | closing
        title: ...
        notes: speaker notes (optional, every type)

Types (text may contain **bold** parts):
    title     subtitle, date
    section   subtitle                              dark divider
    bullets   bullets: [...] (a nested list = sub-bullets), image (optional, shown on the right), caption
    image     image, caption, bullets (optional, short, under the image)
    table     rows: [[header...], [...]], highlight: [row numbers, 1 = first data row], note, col_widths
    stats     items: [{value, label, detail}] (2-4 cards), bullets (optional, under the cards)
    bars      categories, series: {name: [values]}, stacked (bool), note, bullets (optional, on the right)
    closing   bullets                               dark, last slide
"""
from __future__ import annotations

import os
import re

import yaml
from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

W, H = 13.333, 7.5                      # 16:9 wide, inches
M = 0.6                                 # side margin
TITLE_Y, TITLE_H = 0.45, 0.9
BODY_Y = 1.6                            # top of the content area
BODY_B = 6.75                           # bottom of the content area

THEME = dict(dark="0B3C5D", accent="D1495B", second="2E86AB", tint="EAF1F6", text="1F2933", muted="5C6B7A",
             white="FFFFFF", head_font="Cambria", body_font="Calibri")
SERIES_COLORS = ["2E86AB", "0B3C5D", "D1495B", "8FB8DE", "EDAE49"]


def _rgb(h):
    return RGBColor.from_string(h)


def _runs(par, text, size, color, bold=False, font=None, italic=False):
    """Add `text` to paragraph `par`; **x** parts are bold."""
    for i, part in enumerate(re.split(r"\*\*", str(text))):
        if not part:
            continue
        r = par.add_run()
        r.text = part
        f = r.font
        f.size, f.bold, f.italic = Pt(size), bold or (i % 2 == 1), italic
        f.color.rgb = _rgb(color)
        f.name = font or THEME["body_font"]


def _box(slide, x, y, w, h, name=None):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    return tf


def _text(slide, x, y, w, h, text, size, color, bold=False, font=None, align=PP_ALIGN.LEFT,
          anchor=MSO_ANCHOR.TOP, italic=False, name=None):
    tf = _box(slide, x, y, w, h, name)
    tf.vertical_anchor = anchor
    lines = text if isinstance(text, list) else [text]
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        _runs(p, line, size, color, bold, font, italic)
    return tf


def _bullet(p, level):
    """Real bullet (buChar) with a hanging indent."""
    pPr = p._p.get_or_add_pPr()
    ind = 0.28 + 0.3 * level
    pPr.set("marL", str(int(Inches(ind))))
    pPr.set("indent", str(int(-Inches(0.24))))
    for tag in ("a:buNone", "a:buChar", "a:buAutoNum"):
        for e in pPr.findall(qn(tag)):
            pPr.remove(e)
    bf = pPr.makeelement(qn("a:buFont"), {"typeface": "Arial"})
    bc = pPr.makeelement(qn("a:buChar"), {"char": "•" if level == 0 else "–"})
    pPr.append(bf)
    pPr.append(bc)


def _bullets(slide, x, y, w, h, items, size=18, color=None, name="Bullets"):
    tf = _box(slide, x, y, w, h, name)
    color = color or THEME["text"]
    first = True

    def add(items, level):
        nonlocal first
        for it in items:
            if isinstance(it, list):
                add(it, level + 1)
                continue
            p = tf.paragraphs[0] if first else tf.add_paragraph()
            first = False
            _bullet(p, level)
            p.space_after = Pt(9 if level == 0 else 5)
            _runs(p, it, size if level == 0 else size - 2, color if level == 0 else THEME["muted"])
    add(items or [], 0)
    return tf


def _background(slide, color):
    f = slide.background.fill
    f.solid()
    f.fore_color.rgb = _rgb(color)


def _title(slide, title):
    _text(slide, M, TITLE_Y, W - 2 * M, TITLE_H, title, 32, THEME["dark"], bold=True, font=THEME["head_font"],
          anchor=MSO_ANCHOR.MIDDLE, name="Title")


def _footer(slide, footer, number):
    if footer:
        _text(slide, M, 7.0, 8, 0.3, footer, 10, THEME["muted"], name="Footer")
    _text(slide, W - M - 1, 7.0, 1, 0.3, str(number), 10, THEME["muted"], align=PP_ALIGN.RIGHT, name="Slide number")


def _card(slide, x, y, w, h, fill=None, name=None):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.adjustments[0] = 0.06
    s.fill.solid()
    s.fill.fore_color.rgb = _rgb(fill or THEME["tint"])
    s.line.fill.background()
    s.shadow.inherit = False
    if name:
        s.name = name
    return s


def _picture(slide, path, x, y, w, h, name="Figure"):
    """Picture fitted inside the box (aspect kept), centred."""
    with Image.open(path) as im:
        iw, ih = im.size
    s = min(w / iw, h / ih)
    pw, ph = iw * s, ih * s
    pic = slide.shapes.add_picture(path, Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))
    pic.name = name
    return pic


# ---- slide types -----------------------------------------------------------------------------------------------

def _s_title(prs, sl, s, ctx):
    _background(sl, THEME["dark"])
    _text(sl, M + 0.2, 2.0, W - 2 * M - 0.4, 2.0, s["title"], 40, THEME["white"], bold=True, font=THEME["head_font"],
          anchor=MSO_ANCHOR.BOTTOM, name="Title")
    if s.get("subtitle"):
        _text(sl, M + 0.2, 4.25, W - 2 * M - 0.4, 1.2, s["subtitle"], 20, "CFE0EC", name="Subtitle")
    if s.get("date"):
        _text(sl, M + 0.2, 6.3, 6, 0.4, s["date"], 14, "9DB7CB", name="Date")


def _s_section(prs, sl, s, ctx):
    _background(sl, THEME["dark"])
    if s.get("number") is not None:
        _text(sl, M + 0.2, 1.4, 3, 1.0, f"{s['number']:02d}" if isinstance(s["number"], int) else str(s["number"]),
              54, THEME["accent"], bold=True, font=THEME["head_font"], name="Section number")
    _text(sl, M + 0.2, 2.45, W - 2 * M - 0.4, 1.75, s["title"], 38, THEME["white"], bold=True, font=THEME["head_font"],
          anchor=MSO_ANCHOR.BOTTOM, name="Title")
    if s.get("subtitle"):
        _text(sl, M + 0.2, 4.3, W - 2 * M - 0.4, 1.2, s["subtitle"], 18, "CFE0EC", name="Subtitle")


def _s_closing(prs, sl, s, ctx):
    _background(sl, THEME["dark"])
    _text(sl, M + 0.2, 0.7, W - 2 * M - 0.4, 1.0, s["title"], 36, THEME["white"], bold=True, font=THEME["head_font"],
          name="Title")
    _bullets(sl, M + 0.2, 2.0, W - 2 * M - 0.4, 4.6, s.get("bullets"), 20, THEME["white"])


def _s_bullets(prs, sl, s, ctx):
    _title(sl, s["title"])
    img = s.get("image")
    if img:
        _bullets(sl, M, BODY_Y + 0.1, 5.2, BODY_B - BODY_Y, s.get("bullets"), 17)
        cap = s.get("caption")
        ih = BODY_B - BODY_Y - (0.5 if cap else 0)
        _card(sl, 6.25, BODY_Y - 0.1, W - M - 6.25, ih + 0.2, THEME["white"], "Figure frame")
        _picture(sl, ctx.path(img), 6.35, BODY_Y, W - M - 6.45, ih)
        if cap:
            _text(sl, 6.35, BODY_B - 0.35, W - M - 6.45, 0.4, cap, 12, THEME["muted"], italic=True, name="Caption")
    else:
        _bullets(sl, M, BODY_Y + 0.1, W - 2 * M, BODY_B - BODY_Y, s.get("bullets"), 20)


def _s_image(prs, sl, s, ctx):
    _title(sl, s["title"])
    bul, cap = s.get("bullets"), s.get("caption")
    bottom = BODY_B - (0.45 if cap else 0) - (0.35 + 0.42 * len(bul) if bul else 0)
    _picture(sl, ctx.path(s["image"]), M, BODY_Y - 0.1, W - 2 * M, bottom - BODY_Y + 0.1)
    y = bottom + 0.05
    if cap:
        _text(sl, M, y, W - 2 * M, 0.4, cap, 12, THEME["muted"], italic=True, name="Caption")
        y += 0.45
    if bul:
        _bullets(sl, M, y + 0.05, W - 2 * M, BODY_B - y, bul, 16)


def _s_table(prs, sl, s, ctx):
    _title(sl, s["title"])
    rows = s["rows"]
    nr, nc = len(rows), len(rows[0])
    note = s.get("note")
    w = W - 2 * M
    rh = 0.48
    shape = sl.shapes.add_table(nr, nc, Inches(M), Inches(BODY_Y), Inches(w), Inches(rh * nr))
    shape.name = "Table"
    t = shape.table
    widths = s.get("col_widths") or [1] * nc
    tot = float(sum(widths))
    for j, cw in enumerate(widths):
        t.columns[j].width = Emu(int(Inches(w * cw / tot)))
    hi = set(s.get("highlight") or [])
    for i, row in enumerate(rows):
        t.rows[i].height = Inches(rh)
        for j, val in enumerate(row):
            c = t.cell(i, j)
            c.fill.solid()
            head = i == 0
            c.fill.fore_color.rgb = _rgb(THEME["dark"] if head else ("FBE3E6" if i in hi else
                                                                     (THEME["tint"] if i % 2 == 0 else THEME["white"])))
            c.margin_left = c.margin_right = Inches(0.1)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = c.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            _runs(p, "" if val is None else val, 15 if head else 15, THEME["white"] if head else THEME["text"],
                  bold=head or (j == 0))
    if note:
        y = BODY_Y + rh * nr + 0.3
        _bullets(sl, M, y, w, BODY_B - y, note if isinstance(note, list) else [note], 15)


def _s_stats(prs, sl, s, ctx):
    _title(sl, s["title"])
    items = s["items"]
    n = len(items)
    gap = 0.35
    cw = (W - 2 * M - gap * (n - 1)) / n
    ch = 2.7
    for k, it in enumerate(items):
        x = M + k * (cw + gap)
        _card(sl, x, BODY_Y, cw, ch, name=f"Card {k + 1}")
        _text(sl, x + 0.25, BODY_Y + 0.2, cw - 0.5, 1.0, str(it["value"]), 44,
              THEME["accent"] if it.get("accent") else THEME["dark"], bold=True, font=THEME["head_font"],
              name=f"Value {k + 1}")
        _text(sl, x + 0.25, BODY_Y + 1.15, cw - 0.5, 0.6, it.get("label", ""), 16, THEME["text"], bold=True,
              anchor=MSO_ANCHOR.BOTTOM, name=f"Label {k + 1}")
        if it.get("detail"):
            _text(sl, x + 0.25, BODY_Y + 1.9, cw - 0.5, 0.7, it["detail"], 13, THEME["muted"], name=f"Detail {k + 1}")
    if s.get("bullets"):
        _bullets(sl, M, BODY_Y + ch + 0.4, W - 2 * M, BODY_B - BODY_Y - ch - 0.4, s["bullets"], 17)


def _s_bars(prs, sl, s, ctx):
    _title(sl, s["title"])
    side = s.get("bullets")
    cw = 7.4 if side else W - 2 * M
    note = s.get("note")
    chh = BODY_B - BODY_Y - (0.45 if note else 0)
    cd = CategoryChartData()
    cd.categories = s["categories"]
    for name, vals in s["series"].items():
        cd.add_series(name, [None if (s.get("stacked") and v == 0) else v for v in vals])
    kind = XL_CHART_TYPE.BAR_STACKED if s.get("stacked") else XL_CHART_TYPE.COLUMN_CLUSTERED
    gf = sl.shapes.add_chart(kind, Inches(M), Inches(BODY_Y), Inches(cw), Inches(chh), cd)
    gf.name = "Chart"
    ch = gf.chart
    ch.font.size = Pt(13)
    ch.font.name = THEME["body_font"]
    ch.font.color.rgb = _rgb(THEME["text"])
    ch.has_legend = len(s["series"]) > 1
    if ch.has_legend:
        ch.legend.position = XL_LEGEND_POSITION.BOTTOM
        ch.legend.include_in_layout = False
    colors = s.get("colors") or SERIES_COLORS
    plot = ch.plots[0]
    plot.gap_width = 60
    if s.get("stacked"):
        plot.overlap = 100
    for k, ser in enumerate(plot.series):
        ser.format.fill.solid()
        ser.format.fill.fore_color.rgb = _rgb(colors[k % len(colors)])
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.font.size = Pt(12)
    dl.font.bold = True
    dl.number_format = s.get("number_format", "General")
    dl.number_format_is_linked = False
    dl.position = XL_LABEL_POSITION.CENTER if s.get("stacked") else XL_LABEL_POSITION.OUTSIDE_END
    if s.get("stacked"):
        dl.font.color.rgb = _rgb(THEME["white"])
    va = ch.value_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = _rgb("D9E2EA")
    va.format.line.fill.background()
    if s.get("y_min") is not None:
        va.minimum_scale = s["y_min"]
    if s.get("y_max") is not None:
        va.maximum_scale = s["y_max"]
    ch.category_axis.format.line.color.rgb = _rgb("B8C4CE")
    if s.get("stacked"):
        ch.category_axis.reverse_order = True          # horizontal bars: first category on top
    ch.category_axis.tick_labels.font.size = Pt(13)
    if s.get("y_title"):
        va.has_title = True
        va.axis_title.text_frame.text = s["y_title"]
        va.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(12)
    if note:
        _text(sl, M, BODY_B - 0.35, cw, 0.4, note, 12, THEME["muted"], italic=True, name="Caption")
    if side:
        _bullets(sl, M + cw + 0.5, BODY_Y + 0.2, W - 2 * M - cw - 0.5, BODY_B - BODY_Y - 0.4, side, 17)


TYPES = dict(title=_s_title, section=_s_section, closing=_s_closing, bullets=_s_bullets, image=_s_image,
             table=_s_table, stats=_s_stats, bars=_s_bars)
DARK = {"title", "section", "closing"}


class _Ctx:
    def __init__(self, base):
        self.base = base

    def path(self, p):
        q = p if os.path.isabs(p) else os.path.join(self.base, p)
        if not os.path.exists(q):
            raise FileNotFoundError(f"figure not found: {p}")
        return q


def build_deck(outline_path: str, output: str | None = None) -> str:
    """Build the .pptx described by the YAML outline; returns the written path."""
    with open(outline_path, encoding="utf-8") as f:
        spec = yaml.safe_load(f)
    base = os.path.dirname(os.path.abspath(outline_path))
    deck = spec.get("deck", {})
    ctx = _Ctx(base)
    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(W), Inches(H)
    prs.core_properties.title = deck.get("title", "")
    blank = prs.slide_layouts[6]
    n = 0
    for k, s in enumerate(spec.get("slides") or [], 1):
        kind = s.get("type", "bullets")
        if kind not in TYPES:
            raise ValueError(f"slide {k}: unknown type {kind!r} (types: {', '.join(TYPES)})")
        if s.get("skip"):
            continue
        sl = prs.slides.add_slide(blank)
        n += 1
        try:
            TYPES[kind](prs, sl, s, ctx)
        except KeyError as e:
            raise ValueError(f"slide {k} ({kind}): missing field {e}") from None
        if kind not in DARK:
            _footer(sl, deck.get("footer"), n)
        if s.get("notes"):
            sl.notes_slide.notes_text_frame.text = str(s["notes"])
    out = output or deck.get("output") or "deck.pptx"
    out = out if os.path.isabs(out) else os.path.join(base, out)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    prs.save(out)
    return out
