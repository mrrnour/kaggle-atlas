"""The end-to-end pipeline chart (user 2026-12-22): raw / ETL → keys → feature families · steps →
model inputs · features → models → how they are combined → submission.

One solution's pipeline (``pipeline_of``) is plain data, drawn by the solution card and the
meta-study's tab (insights_page.html, ``pipelineSvg``) and by the report's export (``svg``) with
the same layout rules: fixed columns, so solutions of one competition stacked one above the other
line up by eye (``compare``: the feature families any of them has, a dashed slot where one lacks
it, and the deepest combining chain). A feature step's family is the Feature families catalog's
(catalog/feature_families.yml, ``feature_study.load_families``); rebuilding an entity key is its
own column, Keys. Nothing is invented: a column a solution says nothing about is "none reported".
"""

from __future__ import annotations

import html
from functools import cache
from typing import Any

from kaggle_atlas.feature_study import Families, load_families

Json = dict[str, Any]
KEY = "rebuild an entity key"
COLUMN_TITLES = {"etl": "Raw / ETL", "keys": "Keys", "fe": "Feature families · steps",
                 "inputs": "Model inputs · features", "models": "Models",
                 "combine": "How they are combined", "out": "Submission"}
WIDTH = {"etl": 150, "keys": 130, "fe": 190, "inputs": 180, "models": 150, "combine": 140,
         "out": 92}
GAP, BOX, ROW, TOP = 22, 24, 30, 22  # px between columns, box height, row pitch, title band
SHOWN_CATEGORIES = 4  # input categories drawn; the rest are one "N more" box
# one colour per column and feature family (the page's series variables; neutral for the rest)
COLOUR = {"etl": "--s1", "keys": "--s4", "aggregation": "--s2", "window-and-time": "--s6",
          "transformation": "--s3", "encoding": "--s5", "entities-and-similarity": "--s8",
          "missing-values": "--s7"}
HEX = {"--s1": "#5b9be6", "--s2": "#3ddc84", "--s3": "#d8d8a0", "--s4": "#e0a030",
       "--s5": "#e07ab0", "--s6": "#38c6d9", "--s7": "#8a6cf0", "--s8": "#ef6b6b",
       "--neutral": "#5f6e6a"}
LABEL = {"text-image-signal": "Text, image and signal"}


@cache
def _families() -> Families:
    return load_families()


def family_label(family: str) -> str:
    return LABEL.get(family) or family.replace("-", " ").capitalize()


def place(step: Json) -> tuple[str | None, str | None]:
    """(column, feature family) of a step: ETL steps → etl, rebuilding an entity key → keys,
    another feature step → fe and its family (the catalog's, by its technique, else its name);
    any other stage → (None, None)."""
    stage = step.get("stage")
    if stage == "ETL":
        return "etl", None
    if stage != "Feature engineering":
        return None, None
    technique = step.get("technique") or ""
    if technique == KEY:
        return "keys", None
    return "fe", _families().family_of(technique or str(step.get("name") or ""))[0]


def page_table() -> Json:
    """The family table for the page, which places a solution's steps itself (pipelineOf)."""
    f = _families()
    return {"listed": f.listed, "rules": [[fam, p.pattern] for fam, p in f.rules],
            "order": list(f.described), "key": KEY,
            "labels": {k: family_label(k) for k in f.described}}


def _said(step: Json) -> Json:
    return {"name": str(step.get("name") or ""), "how": str(step.get("how") or "")}


def _inputs(cats: dict[str, list[str]] | None, said: str) -> Json | None:
    if not cats:
        return None
    rows = sorted(({"category": k, "n": len(v), "columns": list(v)} for k, v in cats.items()
                   if v), key=lambda r: (-r["n"], r["category"]))  # fmt: skip
    if len(rows) > SHOWN_CATEGORIES + 1:
        rest = rows[SHOWN_CATEGORIES:]
        rows = rows[:SHOWN_CATEGORIES] + [{
            "category": f"{len(rest)} more", "n": sum(r["n"] for r in rest),
            "columns": [f"{r['category']}: {r['n']}" for r in rest]}]
    return {"from": said, "total": sum(len(v) for v in cats.values()), "categories": rows}


def pipeline_of(solution: Json, inputs: dict[str, list[str]] | None = None,
                inputs_from: str = "") -> Json:  # fmt: skip
    """A solution's pipeline as data. ``inputs``: its model's input columns by input category
    (None when not known), ``inputs_from`` whose they are. Models and combining as the card's
    Model structure drew them: the ensemble graph's models, then models found in its code, one
    placeholder when none is named; a combining step that names no inputs takes the models no
    other step takes; what feeds nothing goes to the submission."""
    steps = solution.get("steps") or []
    etl, keys, fams = [], [], {}
    for st in steps:
        col, fam = place(st)
        if col == "etl":
            etl.append(_said(st))
        elif col == "keys":
            keys.append(_said(st))
        elif col == "fe":
            fams.setdefault(fam, []).append(_said(st))
    order = list(_families().described)
    families = [{"family": f, "label": family_label(f), "steps": fams[f]}
                for f in sorted(fams, key=lambda f: order.index(f) if f in order else len(order))]
    graph = solution.get("ensemble_graph") or {}
    base = graph.get("models") or []
    named = {str(x).lower() for m in base for x in [m.get("name"), *(m.get("algorithms") or [])]}
    models = [{"label": ", ".join(m.get("algorithms") or []) or str(m.get("family") or m["name"]),
               "sub": "" if m["name"] in (m.get("algorithms") or []) else str(m["name"]),
               "title": f"{m['name']} ({m.get('family') or 'model'})", "kind": "model",
               "shape": m.get("shape") or "model"} for m in base]
    models += [{"label": st["name"], "sub": "", "title": f"{st['name']}: found in its code",
                "kind": "found", "shape": "model"} for st in steps
               if st.get("origin") == "found in code" and st.get("stage") == "ML model"
               and str(st.get("name")).lower() not in named]  # fmt: skip
    raw_parts = graph.get("parts") or []
    if not models:
        models = [{"label": "not named",
                   "sub": "", "title": "not named in the write-up" if raw_parts
                   else "no model reported", "kind": "placeholder", "shape": "model"}]
    taken = {i for p in raw_parts for k, i in p.get("inputs") or [] if k != "part"}
    free = [i for i in range(len(models)) if i not in taken] or list(range(len(models)))
    parts: list[Json] = []
    for p in raw_parts:
        ins = [list(x) for x in p.get("inputs") or []] or [["model", i] for i in free]
        depth = 1 + max([0] + [parts[i]["depth"] for k, i in ins if k == "part"])
        meta, members = p.get("meta") or [], p.get("members") or []
        parts.append({"label": str(p.get("kind") or "combining"),
                      "type": str(p.get("type") or "averaging"),
                      "sub": "meta: " + ", ".join(meta) if meta else ", ".join(members),
                      "title": f"{p.get('kind')}: {p.get('evidence') or ''}".strip(": "),
                      "depth": depth, "inputs": ins})
    used = {(k, i) for p in parts for k, i in p["inputs"]}
    out = [["model", i] for i in range(len(models)) if ("model", i) not in used]
    out += [["part", j] for j in range(len(parts)) if ("part", j) not in used]
    return {"etl": etl, "keys": keys, "families": families,
            "inputs": _inputs(inputs, inputs_from), "models": models, "parts": parts,
            "to_submission": out}


def compare(pipelines: list[Json]) -> Json:
    """The shared layout of solutions drawn one above the other: every feature family any of
    them has (catalog order), the deepest combining chain."""
    order = list(_families().described)
    have = {f["family"] for p in pipelines for f in p["families"]}
    return {"families": sorted(have, key=lambda f: order.index(f) if f in order else len(order)),
            "depth": max([1] + [q["depth"] for p in pipelines for q in p["parts"]])}


# --- The export's drawing (the page's pipelineSvg draws the same) ----------------------------


def _fit(text: str, width: float, px: float = 6.4) -> str:
    most = max(3, int(width / px))
    return text if len(text) <= most else text[:most - 1] + "…"


def columns(layout: Json) -> list[tuple[str, int, int]]:
    """(column key, x, width) in order; one combining column per level."""
    keys = ["etl", "keys", "fe", "inputs", "models",
            *[f"combine{d}" for d in range(1, layout["depth"] + 1)], "out"]
    out, x = [], 4
    for k in keys:
        w = WIDTH["combine" if k.startswith("combine") else k]
        out.append((k, x, w))
        x += w + GAP
    return out


def items(p: Json, layout: Json) -> dict[str, list[Json]]:
    """Each column's boxes: text, hover, colour, count bar, dashed (a slot the solution lacks or
    a placeholder) and whether edges reach it."""
    def box(text: str, tip: str, colour: str = "--neutral", n: int | None = None,
            ghost: bool = False) -> Json:  # fmt: skip
        return {"text": text, "tip": tip, "colour": colour, "n": n, "ghost": ghost}

    none = box("none reported", "the solution reports none", ghost=True)
    def lines(ss: list[Json]) -> str:
        return "\n".join(f"{s['name']}: {s['how']}" if s["how"] else s["name"] for s in ss)

    col: dict[str, list[Json]] = {
        "etl": [box(s["name"], lines([s]), COLOUR["etl"]) for s in p["etl"]] or [
            box("train file as given", "no ETL step reported", ghost=True)],
        "keys": [box(s["name"], lines([s]), COLOUR["keys"]) for s in p["keys"]] or [
            box("none", "no entity key rebuilt", ghost=True)]}
    have = {f["family"]: f for f in p["families"]}
    fe = []
    for fam in layout["families"]:
        f = have.get(fam)
        fe.append(box(f["label"], lines(f["steps"]), COLOUR.get(fam, "--neutral"),
                      len(f["steps"])) if f else
                  box(family_label(fam), f"{family_label(fam)}: none in this solution",
                      COLOUR.get(fam, "--neutral"), ghost=True) | {"slot": True})
    col["fe"] = fe or [none]
    inp = p.get("inputs")
    col["inputs"] = [box(c["category"], f"{c['category']}: {c['n']}\n"
                         + ", ".join(c["columns"][:20]) + (" …" if len(c["columns"]) > 20 else ""),
                         n=c["n"]) for c in inp["categories"]] if inp else [
        box("not known", "no model file read for this solution", ghost=True)]
    col["models"] = [box(m["label"], m["title"] + (f"\n{m['sub']}" if m["sub"] else ""),
                         "--s1", ghost=m["kind"] != "model") for m in p["models"]]
    for d in range(1, layout["depth"] + 1):
        col[f"combine{d}"] = [box(q["label"], q["title"] + (f"\n{q['sub']}" if q["sub"] else ""),
                                  "--s2") for q in p["parts"] if q["depth"] == d]
    if not p["parts"]:
        col["combine1"] = [box("none" if len(p["models"]) == 1 else "not reported",
                               "one model, nothing to combine" if len(p["models"]) == 1
                               else "how the models are combined is not reported", ghost=True)]
    col["out"] = [box("submission", "the predictions written for Kaggle", "--neutral")]
    return col


def svg(p: Json, layout: Json | None = None, hexes: dict[str, str] = HEX) -> str:
    """The pipeline as inline SVG for the export: a title per column, a box per step group
    (hover: its steps and how), count bars, buses between the first columns, the models'
    inputs to each combining step, what feeds nothing to the submission."""
    layout = layout or compare([p])
    cols = columns(layout)
    col = items(p, layout)
    rows = max(len(col.get(k) or []) for k, _, _ in cols)
    height = TOP + rows * ROW + 4
    width = cols[-1][1] + cols[-1][2] + 4
    e = html.escape
    mid: dict[str, list[float]] = {}
    shapes, edges = [], []
    for k, x, w in cols:
        title = COLUMN_TITLES["combine" if k.startswith("combine") else k]
        if k.startswith("combine") and k != "combine1":
            title = ""
        shapes.append(f'<text x="{x}" y="13" class="v">{e(_fit(title, w + GAP, 6))}</text>')
        boxes = col.get(k) or []
        top = TOP + (rows - len(boxes)) * ROW / 2
        mid[k] = []
        most = max([b["n"] or 0 for b in boxes] + [1])
        for j, b in enumerate(boxes):
            y = top + j * ROW
            mid[k].append(-1 if b["ghost"] and b.get("slot") else y + BOX / 2)
            c = hexes.get(b["colour"], hexes["--neutral"])
            if b["ghost"]:
                rect = (f'<rect x="{x}" y="{y}" width="{w}" height="{BOX}" rx="4" fill="none" '
                        f'stroke="{c if b.get("slot") else "#5f6e6a"}" stroke-dasharray="4 3"/>')
                ink = "#93a6a1"
            else:
                rect = (f'<rect x="{x}" y="{y}" width="{w}" height="{BOX}" rx="4" fill="#13201f" '
                        f'stroke="#3a4c47"/><rect x="{x}" y="{y}" width="4" height="{BOX}" '
                        f'rx="2" fill="{c}"/>')
                ink = "#eef5f3"
            bar, count = "", ""
            if b["n"] is not None and not b["ghost"]:
                bw = max(3.0, (w - 40) * b["n"] / most)
                bar = (f'<rect x="{x + 8}" y="{y + BOX - 5}" width="{bw:.1f}" height="3" '
                       f'rx="1.5" fill="{c if b["colour"] != "--neutral" else "#93a6a1"}"/>')
                count = (f'<text x="{x + w - 6}" y="{y + 15}" text-anchor="end" '
                         f'font-weight="600" fill="{ink}">{b["n"]:,}</text>')
            room = w - (40 if count else 14)
            shapes.append(f'<g><title>{e(b["tip"])}</title>{rect}{bar}'
                          f'<text x="{x + 9}" y="{y + 15}" fill="{ink}">'
                          f'{e(_fit(b["text"], room))}</text>{count}</g>')

    def link(a: tuple[float, float], b: tuple[float, float]) -> None:
        mx = (a[0] + b[0]) / 2
        edges.append(f'<path d="M{a[0]} {a[1]:.1f} C{mx} {a[1]:.1f} {mx} {b[1]:.1f} {b[0]} '
                     f'{b[1]:.1f}"/>')

    at = {k: (x, w) for k, x, w in cols}
    flow = ["etl", "keys", "fe", "inputs", "models"]
    for a, b in zip(flow, flow[1:], strict=False):  # a bus: every box of a to every box of b
        ax, aw = at[a]
        bx = at[b][0]
        ys, zs = [y for y in mid[a] if y >= 0], [y for y in mid[b] if y >= 0]
        if not ys or not zs:
            continue
        rail = ax + aw + GAP / 2
        edges += [f'<path d="M{ax + aw} {y:.1f} H{rail}"/>' for y in ys]
        lo, hi = min(ys + zs), max(ys + zs)
        edges.append(f'<path d="M{rail} {lo:.1f} V{hi:.1f}"/>')
        edges += [f'<path d="M{rail} {z:.1f} H{bx}"/>' for z in zs]
    right = lambda k, j: (at[k][0] + at[k][1], mid[k][j])  # noqa: E731
    left = lambda k, j: (at[k][0], mid[k][j])  # noqa: E731
    where = {}  # a part's column and row
    for d in range(1, layout["depth"] + 1):
        for j, q in enumerate([q for q in p["parts"] if q["depth"] == d]):
            where[id(q)] = (f"combine{d}", j)
    for q in p["parts"]:
        ck, cj = where[id(q)]
        for kind, i in q["inputs"]:
            src = ("models", i) if kind == "model" else where[id(p["parts"][i])]
            link(right(*src), left(ck, cj))
    last = cols[-1][0]
    if not p["parts"]:
        for i in range(len(p["models"])):
            link(right("models", i), left("combine1", 0))
        link(right("combine1", 0), left(last, 0))
    else:
        for kind, i in p["to_submission"]:
            link(right(*(("models", i) if kind == "model" else where[id(p["parts"][i])])),
                 left(last, 0))
    return (f'<svg class="chart pipe" viewBox="0 0 {width} {height}" width="{width}" '
            f'font-size="11"><g fill="none" stroke="#46514f" stroke-width="1.3">'
            + "".join(edges) + "</g>" + "".join(shapes) + "</svg>")
