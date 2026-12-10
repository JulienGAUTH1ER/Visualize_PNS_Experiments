"""Read the plotted lines of a MATLAB figure file (.fig) saved by MATLAB R2014b or later, without MATLAB.

Since R2014b a .fig is a MAT v5 file whose graphics are MATLAB objects (MCOS). scipy reads the MAT container but
not the objects: they sit, serialized, in the hidden `__function_workspace__` variable. That variable is itself a MAT v5
stream holding one `FileWrapper__` cell array:

    cell 0      metadata (uint8): names table + class table + object table + property tables
    cell 1      empty
    cell 2...   property values (cell index = value + 2)

Metadata layout (little endian uint32): version, number of names, 8 region offsets, then the names (NUL-terminated),
then the regions: classes (4 uint32 each: package name, class name, 0, 0), property table 1, objects (6 uint32 each:
class, 0, 0, table-1 entry, table-2 entry, dependency), property table 2. A property-table entry is
`n, n x (name index, type, value)` padded to 8 bytes; type 0 = value is a name (enum), 1 = value is a cell index,
2 = value is the literal. Object references are uint32 arrays starting with 0xDD000000.

Only what is needed here is decoded: the `matlab.graphics.chart.primitive.Line` objects (XData, YData, DisplayName,
Color) and the axis texts (title, labels).
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np

LINE_CLASS = "matlab.graphics.chart.primitive.Line"
TEXT_CLASS = "matlab.graphics.primitive.Text"


def _file_wrapper_cells(path) -> np.ndarray:
    from scipy.io import loadmat
    from scipy.io.matlab._mio5 import MatFile5Reader
    m = loadmat(str(path), squeeze_me=False, struct_as_record=False)
    if "__function_workspace__" not in m:
        raise ValueError(f"{Path(path).name}: no MATLAB objects (figure saved before R2014b?)")
    fw = m["__function_workspace__"].ravel().tobytes()
    # the subsystem stream has no 116-byte text header: add one (version + endian bytes come from the stream)
    stream = b"MATLAB 5.0 MAT-file".ljust(116, b" ") + b"\x00" * 8 + fw[:4] + fw[8:]
    r = MatFile5Reader(io.BytesIO(stream), squeeze_me=False, struct_as_record=False)
    r.mat_stream.seek(0)
    r.initialize_read()
    r.mat_stream.seek(128)
    hdr, _ = r.read_var_header()
    v = r.read_var_array(hdr, process=True)[0, 0]
    return np.ravel(v.MCOS[0]["arr"])


def _objects(cells) -> dict:
    """{object id: (class name, {property: value})}."""
    b = np.asarray(cells[0]).ravel().astype(np.uint8).tobytes()

    def u32(off, n=1):
        return np.frombuffer(b, "<u4", n, off)
    n_names = int(u32(4)[0])
    offs = u32(8, 8)
    names, pos = [], 40
    while len(names) < n_names:
        end = b.index(b"\x00", pos)
        names.append(b[pos:end].decode("latin-1"))
        pos = end + 1

    def name(i):
        return names[i - 1] if i > 0 else ""
    cls = u32(offs[0], (offs[1] - offs[0]) // 4).reshape(-1, 4)
    classes = [".".join(x for x in (name(p), name(c)) if x) for p, c, _, _ in cls]
    objs = u32(offs[2], (offs[3] - offs[2]) // 4).reshape(-1, 6)

    def table(start, stop):
        out, p = [], start + 8                       # the first entry is empty
        while p < stop:
            n = int(u32(p)[0]); p += 4
            out.append(u32(p, 3 * n).reshape(-1, 3) if n else np.zeros((0, 3), "<u4")); p += 12 * n
            p += (8 - p % 8) % 8
        return out
    t1, t2 = table(offs[1], offs[2]), table(offs[3], offs[4])
    out = {}
    for oid, (c, _, _, s1, s2, _) in enumerate(objs):
        if oid == 0:
            continue
        trip = t1[s1 - 1] if s1 else (t2[s2 - 1] if s2 else np.zeros((0, 3), "<u4"))
        props = {}
        for ni, typ, val in trip:
            props[name(ni)] = name(val) if typ == 0 else (cells[val + 2] if typ == 1 else int(val))
        out[oid] = (classes[c], props)
    return out


def _text(v) -> str:
    a = np.asarray(v).ravel()
    return " ".join(str(x) for x in a.tolist()) if a.size and a.dtype.kind in "U" else ""


def read_fig_lines(path) -> dict:
    """dict(lines=[dict(name, x, y, color)], texts=[str]) of a .fig file (MATLAB R2014b or later)."""
    objs = _objects(_file_wrapper_cells(path))
    lines, texts = [], []
    for cls, p in objs.values():
        if cls == LINE_CLASS and "XData_I" in p and "YData_I" in p:
            lines.append(dict(name=_text(p.get("DisplayName_I", "")),
                              x=np.asarray(p["XData_I"], float).ravel(), y=np.asarray(p["YData_I"], float).ravel(),
                              color=np.asarray(p.get("Color_I", [np.nan] * 3), float).ravel()))
        elif cls == TEXT_CLASS and "String_I" in p:
            texts.append(_text(p["String_I"]))
    return dict(lines=lines, texts=texts)
