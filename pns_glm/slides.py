"""PowerPoint deck from a YAML outline (`python -m pns_glm.cli slides <outline.yaml>`).

The outline holds the text and the choice of figures; this module only does the layout, so the deck is edited by
editing the outline and rebuilding. Changes made directly in PowerPoint are lost at the next build.

Look: white slides, small centred bold underlined title at the top, content in rectangles outlined in colour
(blue, yellow, red, green, grey) whose text starts with a bold lead ("**Label:** text"), figure on the left and boxes
on the right. With `deck.template` (an existing .pptx), the deck keeps that file's theme (fonts, colours, masters)
and reuses its first slide as the title slide; its other slides are left out.

Outline:

    deck:
      title: Deck title                      # file properties
      template: C:/path/example.pptx         # optional
      output: outputs/slides/deck.pptx       # relative to the outline's folder unless absolute
    slides:
      - type: title | section | bullets | image | table | stats | bars | closing
        title: ...
        notes: speaker notes (optional, every type)
        skip: true                           # optional: slide left out

Types (text may contain **bold** parts; a list right after an item = its sub-items, in the same box):
    title     subtitle, bullets, date
    section   subtitle
    bullets   bullets (one box per item), image (optional, on the left), caption
    image     image, caption, bullets (optional, one grey box under the figure)
    table     rows: [[header...], [...]], highlight: [row numbers, 1 = first data row], col_widths, note
    stats     items: [{value, label, detail, accent}] (2-4 boxes), bullets (optional, grey box under them)
    bars      categories, series: {name: [values]}, stacked, colors, number_format, y_min, y_max, y_title, note,
              bullets (optional, boxes on the right)
    closing   bullets (numbered rows)
"""
from __future__ import annotations

import copy
import math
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
M = 0.5                                 # side margin
TOP = 0.8                               # top of the content area
BOTTOM = 7.0                            # bottom of the content area
GAP = 0.2                               # between boxes

TEXT, MUTED = "1F1F1F", "595959"
BLUE, YELLOW, RED, GREEN, GREY, NAVY = "1F9BD7", "F0B000", "E02020", "2E9E4F", "8C8C8C", "1F4E79"
BOX_COLORS = [BLUE, YELLOW, RED, GREEN, NAVY, GREY]
SERIES_COLORS = [BLUE, NAVY, RED, YELLOW, GREEN]
CHAR_W = 0.53                           # mean character width / font size, for the height of a box


def _rgb(h):
    return RGBColor.from_string(h)


def _runs(par, text, size, color=TEXT, bold=False, italic=False):
    """Add `text` to paragraph `par`; **x** parts are bold. The font is the theme's."""
    for i, part in enumerate(re.split(r"\*\*", str(text))):
        if not part:
            continue
        r = par.add_run()
        r.text = part
        f = r.font
        f.size, f.bold, f.italic = Pt(size), bold or (i % 2 == 1), italic
        f.color.rgb = _rgb(color)


def _plain(text):
    return re.sub(r"\*\*", "", str(text))


def _lines(text, width, size):
    """Number of lines of `text` in a box `width` inches wide."""
    per_line = max(1, int(width * 72 / (size * CHAR_W)))
    return max(1, math.ceil(len(_plain(text)) / per_line))


def _text(slide, x, y, w, h, text, size, color=TEXT, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
          italic=False, underline=False, name=None):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    for i, line in enumerate(text if isinstance(text, list) else [text]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        _runs(p, line, size, color, bold, italic)
        if underline:
            for r in p.runs:
                r.font.underline = True
    return tf


def _bullet(p, level):
    """Real bullet (buChar) with a hanging indent."""
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(int(Inches(0.22 + 0.25 * level))))
    pPr.set("indent", str(int(-Inches(0.2))))
    for tag in ("a:buNone", "a:buChar", "a:buAutoNum", "a:buFont"):
        for e in pPr.findall(qn(tag)):
            pPr.remove(e)
    pPr.append(pPr.makeelement(qn("a:buFont"), {"typeface": "Arial"}))
    pPr.append(pPr.makeelement(qn("a:buChar"), {"char": "•"}))


def _groups(items):
    """[a, [a1, a2], b] -> [(a, [a1, a2]), (b, [])]"""
    out = []
    for it in items or []:
        if isinstance(it, list) and out:
            out[-1][1].extend(x for x in it if not isinstance(x, list))
        elif not isinstance(it, list):
            out.append((it, []))
    return out


def _box_height(head, subs, w, size):
    inner = w - 0.24
    n = _lines(head, inner, size) + sum(_lines(s, inner - 0.25, size) for s in subs)
    return n * size * 1.22 / 72 + 0.06 * len(subs) + 0.24


def _box(slide, x, y, w, h, head, subs=(), color=BLUE, size=14, name=None):
    """Rectangle outlined in `color`, no fill; `head` then bulleted `subs`."""
    s = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.background()
    s.line.color.rgb = _rgb(color)
    s.line.width = Pt(1.5)
    s.shadow.inherit = False
    if name:
        s.name = name
    tf = s.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.12)
    tf.margin_top = tf.margin_bottom = Inches(0.08)
    tf.vertical_anchor = MSO_ANCHOR.TOP
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    p.space_after = Pt(4)
    _runs(p, head, size)
    for t in subs:
        p = tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.space_after = Pt(3)
        _bullet(p, 0)
        _runs(p, t, size)
    return s


def _box_stack(slide, x, y, w, bottom, items, size=14, colors=None, name="Box"):
    """One box per item, top to bottom; the font goes down to 12 pt if they do not fit."""
    groups = _groups(items)
    if not groups:
        return y
    colors = colors or BOX_COLORS
    for sz in (size, size - 1, size - 2):
        hs = [_box_height(h, s, w, sz) for h, s in groups]
        if sum(hs) + GAP * (len(hs) - 1) <= bottom - y:
            break
    for k, ((head, subs), h) in enumerate(zip(groups, hs)):
        _box(slide, x, y, w, h, head, subs, colors[k % len(colors)], sz, f"{name} {k + 1}")
        y += h + GAP
    return y - GAP


def _summary(slide, x, y, w, items, size=14, color=GREY, name="Summary"):
    """All the items in one box (a paragraph each)."""
    groups = _groups(items)
    heads = [h for h, _ in groups]
    h = sum(_lines(t, w - 0.24, size) for t in heads) * size * 1.25 / 72 + 0.22
    s = _box(slide, x, y, w, h, heads[0], (), color, size, name)
    for t in heads[1:]:
        p = s.text_frame.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.space_after = Pt(4)
        _runs(p, t, size)
    return y + h


def _title(slide, title):
    _text(slide, 1.26, 0.12, 10.81, 0.44, title, 20, bold=True, align=PP_ALIGN.CENTER, underline=True, name="Title")


def _picture(slide, path, x, y, w, h, name="Figure", align="center"):
    """Picture fitted inside the box (aspect kept); returns its (x, y, w, h)."""
    with Image.open(path) as im:
        iw, ih = im.size
    s = min(w / iw, h / ih)
    pw, ph = iw * s, ih * s
    px = x + (w - pw) / 2 if align == "center" else x
    pic = slide.shapes.add_picture(path, Inches(px), Inches(y), Inches(pw), Inches(ph))
    pic.name = name
    return px, y, pw, ph


def _caption(slide, x, y, w, text):
    _text(slide, x, y, w, 0.35, text, 12, MUTED, italic=True, name="Caption")
    return y + 0.4


# ---- slide types -----------------------------------------------------------------------------------------------

def _s_title(sl, s, ctx):
    if ctx.title_slide is sl:                   # the template's own title slide: fill its text
        ctx.fill_title_slide(sl, s)
        return
    _text(sl, 1.14, 0.9, 10.87, 1.7, s["title"], 44, bold=True, anchor=MSO_ANCHOR.MIDDLE, name="Title")
    lines = ([s["subtitle"]] if s.get("subtitle") else [])
    tf = _text(sl, 1.14, 3.3, 10.87, 3.0, lines or [""], 20, name="Body")
    for b in s.get("bullets") or []:
        p = tf.add_paragraph()
        _bullet(p, 0)
        _runs(p, b, 20)
    if s.get("date"):
        _text(sl, 1.14, 6.5, 10.87, 0.4, s["date"], 12, MUTED, name="Date")


def _s_section(sl, s, ctx):
    for el in ctx.decorations:                  # the template's title card and motif
        sl.shapes._spTree.append(copy.deepcopy(el))
    _text(sl, 1.14, 0.9, 10.87, 1.7, s["title"], 40, bold=True, anchor=MSO_ANCHOR.MIDDLE, name="Title")
    if s.get("subtitle"):
        _text(sl, 1.14, 3.3, 10.87, 1.2, s["subtitle"], 20, MUTED, name="Subtitle")


def _s_closing(sl, s, ctx):
    _title(sl, s["title"])
    y = 1.2
    for k, (head, subs) in enumerate(_groups(s.get("bullets")), 1):
        c = sl.shapes.add_shape(MSO_SHAPE.OVAL, Inches(0.8), Inches(y + 0.05), Inches(0.5), Inches(0.5))
        c.fill.solid()
        c.fill.fore_color.rgb = _rgb(BLUE)
        c.line.fill.background()
        c.shadow.inherit = False
        c.name = f"Number {k}"
        p = c.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        _runs(p, str(k), 18, "FFFFFF", bold=True)
        c.text_frame.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf = _text(sl, 1.55, y, W - 1.55 - M - 0.3, 0.9, head, 18, name=f"Point {k}")
        for t in subs:
            p = tf.add_paragraph()
            _bullet(p, 0)
            _runs(p, t, 15, MUTED)
        y += max(0.95, 0.42 * (_lines(head, W - 2.4, 18) + len(subs)) + 0.35)


def _s_bullets(sl, s, ctx):
    _title(sl, s["title"])
    img = s.get("image")
    if img:
        cap = s.get("caption")
        fw = s.get("image_width", 7.8)
        px, py, pw, ph = _picture(sl, ctx.path(img), M, TOP, fw, BOTTOM - TOP - (0.45 if cap else 0), align="left")
        if cap:
            _caption(sl, px, py + ph + 0.08, pw, cap)
        x = px + pw + 0.3
        _box_stack(sl, x, TOP, W - M - x, BOTTOM, s.get("bullets"))
    else:
        _box_stack(sl, M + 0.05, TOP + 0.2, W - 2 * M - 0.1, BOTTOM, s.get("bullets"), 16)


def _s_image(sl, s, ctx):
    _title(sl, s["title"])
    bul, cap = s.get("bullets"), s.get("caption")
    w = W - 2 * M
    hb = (sum(_lines(t, w - 0.24, 14) for t, _ in _groups(bul)) * 14 * 1.25 / 72 + 0.22 + 0.25) if bul else 0
    px, py, pw, ph = _picture(sl, ctx.path(s["image"]), M, TOP, w, BOTTOM - TOP - hb - (0.45 if cap else 0))
    y = py + ph + 0.08
    if cap:
        y = _caption(sl, M, y, w, cap)
    if bul:
        _summary(sl, M, y + 0.1, w, bul)


def _s_table(sl, s, ctx):
    _title(sl, s["title"])
    rows = s["rows"]
    nr, nc = len(rows), len(rows[0])
    w = W - 2 * M
    rh = 0.45
    shape = sl.shapes.add_table(nr, nc, Inches(M), Inches(TOP + 0.1), Inches(w), Inches(rh * nr))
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
            c.fill.fore_color.rgb = _rgb(BLUE if i == 0 else ("FDE2E2" if i in hi else
                                                               ("F2F2F2" if i % 2 == 0 else "FFFFFF")))
            c.margin_left = c.margin_right = Inches(0.1)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.text_frame.word_wrap = True
            p = c.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            _runs(p, "" if val is None else val, 14, "FFFFFF" if i == 0 else TEXT, bold=i == 0 or j == 0)
    note = s.get("note")
    if note:
        _summary(sl, M, TOP + 0.1 + rh * nr + 0.4, w, note if isinstance(note, list) else [note])


def _s_stats(sl, s, ctx):
    _title(sl, s["title"])
    items = s["items"]
    n = len(items)
    gap = 0.3
    cw = (W - 2 * M - gap * (n - 1)) / n
    ch = 2.5
    for k, it in enumerate(items):
        x = M + k * (cw + gap)
        col = RED if it.get("accent") else BOX_COLORS[k % 4]
        b = sl.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(TOP + 0.1), Inches(cw), Inches(ch))
        b.fill.background()
        b.line.color.rgb = _rgb(col)
        b.line.width = Pt(1.5)
        b.shadow.inherit = False
        b.name = f"Stat {k + 1}"
        _text(sl, x + 0.2, TOP + 0.25, cw - 0.4, 0.85, str(it["value"]), 40, col if it.get("accent") else TEXT,
              bold=True, name=f"Value {k + 1}")
        _text(sl, x + 0.2, TOP + 1.1, cw - 0.4, 0.6, it.get("label", ""), 15, bold=True, anchor=MSO_ANCHOR.BOTTOM,
              name=f"Label {k + 1}")
        if it.get("detail"):
            _text(sl, x + 0.2, TOP + 1.8, cw - 0.4, 0.7, it["detail"], 13, MUTED, name=f"Detail {k + 1}")
    if s.get("bullets"):
        _summary(sl, M, TOP + 0.1 + ch + 0.4, W - 2 * M, s["bullets"])


def _s_bars(sl, s, ctx):
    _title(sl, s["title"])
    side = s.get("bullets")
    cw = 7.8 if side else W - 2 * M
    note = s.get("note")
    chh = BOTTOM - TOP - (0.45 if note else 0)
    cd = CategoryChartData()
    cd.categories = s["categories"]
    for name, vals in s["series"].items():
        cd.add_series(name, [None if (s.get("stacked") and v == 0) else v for v in vals])
    kind = XL_CHART_TYPE.BAR_STACKED if s.get("stacked") else XL_CHART_TYPE.COLUMN_CLUSTERED
    gf = sl.shapes.add_chart(kind, Inches(M), Inches(TOP), Inches(cw), Inches(chh), cd)
    gf.name = "Chart"
    ch = gf.chart
    ch.font.size = Pt(13)
    ch.font.color.rgb = _rgb(TEXT)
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
        ser.format.fill.fore_color.rgb = _rgb(str(colors[k % len(colors)]))
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.font.size = Pt(12)
    dl.font.bold = True
    dl.number_format = s.get("number_format", "General")
    dl.number_format_is_linked = False
    dl.position = XL_LABEL_POSITION.CENTER if s.get("stacked") else XL_LABEL_POSITION.OUTSIDE_END
    if s.get("stacked"):
        dl.font.color.rgb = _rgb("FFFFFF")
    va = ch.value_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = _rgb("D9D9D9")
    va.format.line.fill.background()
    if s.get("y_min") is not None:
        va.minimum_scale = s["y_min"]
    if s.get("y_max") is not None:
        va.maximum_scale = s["y_max"]
    ca = ch.category_axis
    ca.format.line.color.rgb = _rgb("BFBFBF")
    ca.tick_labels.font.size = Pt(13)
    if s.get("stacked"):
        ca.reverse_order = True                  # horizontal bars: first category on top
    if s.get("y_title"):
        va.has_title = True
        va.axis_title.text_frame.text = s["y_title"]
        va.axis_title.text_frame.paragraphs[0].runs[0].font.size = Pt(12)
    if note:
        _caption(sl, M, BOTTOM - 0.35, cw, note)
    if side:
        x = M + cw + 0.3
        _box_stack(sl, x, TOP, W - M - x, BOTTOM, side)


TYPES = dict(title=_s_title, section=_s_section, closing=_s_closing, bullets=_s_bullets, image=_s_image,
             table=_s_table, stats=_s_stats, bars=_s_bars)


class _Ctx:
    def __init__(self, base):
        self.base = base
        self.title_slide = None
        self.decorations = []

    def path(self, p):
        q = p if os.path.isabs(p) else os.path.join(self.base, p)
        if not os.path.exists(q):
            raise FileNotFoundError(f"figure not found: {p}")
        return q

    def fill_title_slide(self, sl, s):
        """Template title slide: title placeholder + its largest text box (subtitle, bullets, small last line)."""
        if sl.shapes.title is not None:
            tf = sl.shapes.title.text_frame
            p = tf.paragraphs[0]
            for r in list(p.runs)[1:]:
                p._p.remove(r._r)
            for extra in tf.paragraphs[1:]:
                tf._txBody.remove(extra._p)
            (p.runs[0] if p.runs else p.add_run()).text = _plain(s["title"])
        boxes = [sh for sh in sl.shapes if sh.has_text_frame and not sh.is_placeholder and sh.text_frame.text.strip()]
        if not boxes:
            return
        body = max(boxes, key=lambda sh: sh.width * sh.height)
        ps = [p._p for p in body.text_frame.paragraphs]
        first, bul, last = ps[0], (ps[1] if len(ps) > 2 else ps[0]), ps[-1]
        txBody = body.text_frame._txBody
        new = []
        if s.get("subtitle"):
            new.append(_clone_par(first, s["subtitle"]))
        new += [_clone_par(bul, b) for b in s.get("bullets") or []]
        if s.get("date"):
            new.append(_clone_par(last, s["date"]))
        for p in ps:
            txBody.remove(p)
        for p in new or [_clone_par(first, "")]:
            txBody.append(p)


def _clone_par(p_el, text):
    """Copy of paragraph element `p_el` (its format and the format of its first run) holding `text`."""
    p = copy.deepcopy(p_el)
    runs = p.findall(qn("a:r"))
    for e in list(p):
        if e.tag in (qn("a:r"), qn("a:br"), qn("a:fld")):
            p.remove(e)
    r = copy.deepcopy(runs[0]) if runs else p.makeelement(qn("a:r"), {})
    if r.find(qn("a:t")) is None:
        r.append(r.makeelement(qn("a:t"), {}))
    r.find(qn("a:t")).text = _plain(text)
    end = p.find(qn("a:endParaRPr"))
    if end is not None:
        end.addprevious(r)
    else:
        p.append(r)
    return p


def _drop_slides(prs, keep_first):
    lst = prs.slides._sldIdLst
    for sid in list(lst)[(1 if keep_first else 0):]:
        prs.part.drop_rel(sid.rId)
        lst.remove(sid)


def _blank_layout(prs):
    for l in prs.slide_layouts:
        if l.name.lower() == "blank":
            return l
    return prs.slide_layouts[6] if len(prs.slide_layouts) > 6 else prs.slide_layouts[-1]


def build_deck(outline_path: str, output: str | None = None) -> str:
    """Build the .pptx described by the YAML outline; returns the written path."""
    with open(outline_path, encoding="utf-8") as f:
        spec = yaml.safe_load(f)
    base = os.path.dirname(os.path.abspath(outline_path))
    deck = spec.get("deck", {})
    ctx = _Ctx(base)
    slides = [s for s in spec.get("slides") or [] if not s.get("skip")]
    for k, s in enumerate(slides, 1):
        if s.get("type", "bullets") not in TYPES:
            raise ValueError(f"slide {k}: unknown type {s.get('type')!r} (types: {', '.join(TYPES)})")
    tpl = deck.get("template")
    if tpl:
        prs = Presentation(ctx.path(tpl))
        if not len(prs.slides):
            raise ValueError(f"template has no slide: {tpl}")
        first = prs.slides[0]
        full = (prs.slide_width * 0.95, prs.slide_height * 0.95)
        ctx.decorations = [copy.deepcopy(sh._element) for sh in first.shapes
                           if not sh.is_placeholder and not (sh.has_text_frame and sh.text_frame.text.strip())
                           and not (sh.width >= full[0] and sh.height >= full[1])]
        use_first = bool(slides) and slides[0].get("type") == "title"
        _drop_slides(prs, use_first)
        if use_first:
            ctx.title_slide = prs.slides[0]
    else:
        prs = Presentation()
        prs.slide_width, prs.slide_height = Inches(W), Inches(H)
    prs.core_properties.title = deck.get("title", "")
    blank = _blank_layout(prs)
    for k, s in enumerate(slides, 1):
        kind = s.get("type", "bullets")
        sl = ctx.title_slide if (k == 1 and ctx.title_slide is not None) else prs.slides.add_slide(blank)
        try:
            TYPES[kind](sl, s, ctx)
        except KeyError as e:
            raise ValueError(f"slide {k} ({kind}): missing field {e}") from None
        if s.get("notes"):
            sl.notes_slide.notes_text_frame.text = str(s["notes"])
    out = output or deck.get("output") or "deck.pptx"
    out = out if os.path.isabs(out) else os.path.join(base, out)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    prs.save(out)
    return out
