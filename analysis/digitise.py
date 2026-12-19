"""Chart targets from the 2014 Technical Overview by vector extraction (plan task P3.1).

Charts 5.1-5.6 and 6.1 are vector drawings: each response is one polyline of
41 points (h = 0..40, 0 = impact / first simulation quarter). PyMuPDF's
``page.get_drawings()`` gives the exact path coordinates, so no manual
digitising is needed:

- panels are the coloured frames on the page, read in order (a) (b) (c) (d);
- the y axis is calibrated on the tick marks, which are evenly spaced; the step
  is the "nice" value (1, 2, 2.5, 4, 5, 8 x 10^k) closest to the label fit for
  which every label equals its tick value rounded to the label's decimals
  (labels are rounded, e.g. 0.0005 steps print as 0.001, 0.001);
- series are the coloured polylines; with several in a panel, each is named by
  the legend entry drawn in the same colour and dash style.

Each series is written to targets/chart_{chart}_{slug}.csv (quarter, value) and
described in targets/charts.yaml. Coordinates are quantised to a 600 dpi grid, so
each value is exact to +/- half a grid step (``axis.precision``, ~0.1-0.3% of the
axis range). Series numerically identical across charts are flagged
(``identical_to``): Chart 5.1(c) is a copy of Chart 5.2(c) in the source.

Usage:
    python -m analysis.digitise [--pdf PATH] [--out targets/]
"""

import argparse
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
PDF_2014 = ROOT / "resources" / "The Satellite Model of Singapore SMS A Technical Overview.pdf"
TARGETS_DIR = ROOT / "targets"
DIFF, DEV = "pp difference", "% deviation"
NICE = (1.0, 2.0, 2.5, 4.0, 5.0, 8.0)       # Excel axis steps seen: 0.0005, 0.01, 0.1, 0.4, 0.8
TICK_TOL = 0.25          # pt; Excel snaps the bottom tick to the axis line (up to ~0.13 pt off)
GRID_PT = 72 / 600       # path coordinates are quantised to a 600 dpi grid: +/- GRID_PT/2 per point

# chart -> (PDF page, 1-based; shock or scenario; panels). A panel is (title, units, series), series =
# [(legend text or None, slug, model variable, policy)]. Section 5 IRFs are under the endogenous policy.
CHARTS = {
    "5.1": (18, "RES_Y", [
        ("(a) Output Gap", DIFF, [(None, "output_gap", "Y", "endogenous")]),
        ("(b) CPI", DEV, [(None, "cpi", "LCPI", "endogenous")]),
        ("(c) S$NEER", DEV, [("S$NEER", "sneer", "LS", "endogenous"),
                             ("S$REER", "sreer", "LZ", "endogenous")]),
        ("(d) Unemployment Rate", DIFF, [(None, "unemployment", "UNR", "endogenous")])]),
    "5.2": (19, "RES_PIE", [
        ("(a) Output Gap", DIFF, [(None, "output_gap", "Y", "endogenous")]),
        ("(b) YOY CPI Inflation", DIFF, [(None, "cpi_inflation_yoy", "PIE4", "endogenous")]),
        ("(c) S$NEER", DEV, [("S$NEER", "sneer", "LS", "endogenous"),
                             ("S$REER", "sreer", "LZ", "endogenous")]),
        ("(d) Unemployment Rate", DIFF, [(None, "unemployment", "UNR", "endogenous")])]),
    "5.3": (20, "RES_DOT_LS", [
        ("(a) Output Gap", DIFF, [(None, "output_gap", "Y", "endogenous")]),
        ("(b) YOY CPI Inflation", DIFF, [(None, "cpi_inflation_yoy", "PIE4", "endogenous")]),
        ("(c) S$NEER Appreciation", DIFF, [(None, "sneer_appreciation", "DOT_LS", "endogenous")]),
        ("(d) Unemployment Rate", DIFF, [(None, "unemployment", "UNR", "endogenous")])]),
    "5.4": (21, "RES_RS_DIFF", [
        ("(a) Output Gap", DIFF, [(None, "output_gap", "Y", "endogenous")]),
        ("(b) YOY CPI Inflation", DIFF, [(None, "cpi_inflation_yoy", "PIE4", "endogenous")]),
        ("(c) S$NEER Appreciation", DIFF, [(None, "sneer_appreciation", "DOT_LS", "endogenous")]),
        ("(d) Nominal Interest Rate", DIFF, [(None, "interest_rate", "RS", "endogenous")])]),
    "5.5": (22, "RES_G", [
        ("(a) Output Gap", DIFF, [(None, "output_gap", "Y", "endogenous")]),
        ("(b) YOY GDP Growth", DIFF, [(None, "gdp_growth_yoy", "GROWTH4", "endogenous")]),
        ("(c) S$NEER", DEV, [(None, "sneer", "LS", "endogenous")]),
        ("(d) CPI", DEV, [(None, "cpi", "LCPI", "endogenous")])]),
    "5.6": (23, "RES_LGDP_BAR", [
        ("(a) Output Gap", DIFF, [(None, "output_gap", "Y", "endogenous")]),
        ("(b) YOY GDP Growth", DIFF, [(None, "gdp_growth_yoy", "GROWTH4", "endogenous")]),
        ("(c) S$NEER", DEV, [(None, "sneer", "LS", "endogenous")]),
        ("(d) CPI", DEV, [(None, "cpi", "LCPI", "endogenous")])]),
    "6.1": (25, "foreign demand (GDPF path)", [
        ("(a) Foreign GDP Assumption", DEV, [(None, "gdpf", "YF", "both")]),
        ("(b) S$NEER", DEV, [("with Monetary Policy Response", "sneer_endogenous", "LS", "endogenous"),
                             ("Exogenous", "sneer_exogenous", "LS", "exogenous")]),
        ("(c) GDP", DEV, [("with Monetary Policy Response", "gdp_endogenous", "LGDP", "endogenous"),
                          ("GDP", "gdp_exogenous", "LGDP", "exogenous")]),
        ("(d) CPI", DEV, [("with Monetary Policy Response", "cpi_endogenous", "LCPI", "endogenous"),
                          ("CPI", "cpi_exogenous", "LCPI", "exogenous")])]),
}


# Series kept in targets/ but excluded from matching (session-4 decision), with the reason.
EXCLUDE = {
    stem: "Chart 5.1(c) is a copy of Chart 5.2(c) in the source: identical values, and LZ = LS + LCPI holds "
          "with Chart 5.2(b)'s CPI (residual 0.002) but not with Chart 5.1(b)'s (0.36)"
    for stem in ("chart_5_1_sneer", "chart_5_1_sreer")
}


def _num(text):
    try:
        return float(text.replace("−", "-"))
    except ValueError:
        return None


def excel_round(x, decimals):
    """Round half away from zero, as Excel prints axis labels (numpy/Python round half to even)."""
    q = Decimal(repr(round(float(x), 12))).quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP)
    return float(q)


def _decimals(text):
    return len(text.split(".")[1]) if "." in text else 0


def nice_steps(raw):
    """Candidate axis steps m x 10^k (m in NICE), closest to raw first (in log terms)."""
    k = np.floor(np.log10(raw))
    cands = [m * 10**e for e in (k - 1, k, k + 1) for m in NICE]
    return sorted(cands, key=lambda c: abs(np.log(c / raw)))


def calibrate_axis(ticks, labels):
    """Map from page y to value. ticks: tick y positions; labels: [(y centre, text)].

    Returns (slope, intercept, info): value = slope*y + intercept. Raises if the ticks are uneven or a label
    does not equal its tick value rounded to the label's decimals.
    """
    ticks = np.unique(np.round(np.asarray(ticks, float), 1))[::-1]  # bottom first, overlaps merged
    if len(ticks) < 3 or np.ptp(np.diff(ticks)) > TICK_TOL:
        raise ValueError(f"tick marks not evenly spaced: {np.round(ticks, 2)}")
    k, v, texts = [], [], []
    for y, text in labels:
        i = int(np.argmin(np.abs(ticks - y)))
        if abs(ticks[i] - y) < 4:
            k.append(i)
            v.append(_num(text))
            texts.append(text)
    if len(k) < 3:
        raise ValueError("fewer than 3 labels matched to ticks")
    step_raw, v0_raw = np.polyfit(k, v, 1)
    for step in nice_steps(step_raw):
        v0 = round(v0_raw / step) * step
        if all(excel_round(v0 + i * step, _decimals(t)) == _num(t) for i, t in zip(k, texts, strict=True)):
            break
    else:
        raise ValueError(f"no nice axis step reproduces the labels {texts}")
    values = v0 + step * np.arange(len(ticks))
    slope, intercept = np.polyfit(ticks, values, 1)
    resid = np.abs(slope * ticks + intercept - values).max() / abs(slope)
    return slope, intercept, {"step": float(step), "min": float(values[0]), "max": float(values[-1]),
                              "labels_checked": len(k), "tick_residual_pt": float(resid),
                              "precision": float(abs(slope) * GRID_PT / 2)}


def _style(d):
    dashes = d.get("dashes") or ""
    return tuple(np.round(d["color"], 3)), "[]" not in dashes and dashes != ""


def _is_dark(d):
    """Axis furniture (black or dark navy strokes); series and frames are brighter colours."""
    return d.get("color") is not None and max(d["color"]) < 0.5


def panels(page):
    """[(frame rect, drawings inside, words inside)] in reading order (a), (b), (c), (d)."""
    import pymupdf

    drawings, words = page.get_drawings(), page.get_text("words")
    frames = [d for d in drawings if d["type"] == "s" and len(d["items"]) == 1 and d["items"][0][0] == "re"
              and d.get("color") is not None and not _is_dark(d)]
    frames.sort(key=lambda d: (round(d["rect"].y0 / 20), d["rect"].x0))
    out = []
    for fr in frames:
        R = fr["rect"]
        inside = [d for d in drawings if d is not fr and R.contains(d["rect"])]
        ws = [w for w in words if R.contains(pymupdf.Rect(w[:4]))]
        out.append((R, inside, ws))
    return out


def extract_panel(inside, words):
    """{style: values (41,)}, {style: legend text}, axis info for one panel."""
    plot = min((d["rect"] for d in inside if d["type"] == "f" and d.get("fill") == (1.0, 1.0, 1.0)),
               key=lambda r: r.width)
    ticks = []
    for d in inside:
        if d["type"] == "s" and _is_dark(d) and all(it[0] == "l" for it in d["items"]):
            for it in d["items"]:
                p1, p2 = it[1], it[2]
                if abs(p1.y - p2.y) < 0.01 and max(p1.x, p2.x) <= plot.x0 + 0.5 and abs(p1.x - p2.x) < 5:
                    ticks.append(p1.y)
    labels = [((w[1] + w[3]) / 2, w[4]) for w in words if _num(w[4]) is not None and w[2] <= plot.x0 + 1]
    slope, intercept, axis = calibrate_axis(ticks, labels)

    series, legend_lines = {}, {}
    for d in inside:
        if d["type"] != "s" or _is_dark(d) or not all(it[0] == "l" for it in d["items"]):
            continue
        if len(d["items"]) >= 20:
            pts = [d["items"][0][1]] + [it[2] for it in d["items"]]
            xs = np.array([p.x for p in pts])
            if np.ptp(np.diff(xs)) > TICK_TOL:
                raise ValueError("series points are not evenly spaced in x")
            series[_style(d)] = slope * np.array([p.y for p in pts]) + intercept
        elif len(d["items"]) == 1 and abs(d["items"][0][1].y - d["items"][0][2].y) < 0.01:
            legend_lines[_style(d)] = d["rect"]
    legend = {}
    for style, r in legend_lines.items():
        line = [w for w in words if abs((w[1] + w[3]) / 2 - r.y0) < 3 and w[0] >= r.x1 - 1]
        if line:
            legend[style] = " ".join(w[4] for w in sorted(line, key=lambda w: w[0]))
    return series, legend, axis


def _match(spec_series, series, legend):
    """[(spec entry, values)]: one series per spec entry, by legend text (longest match first)."""
    if len(spec_series) == 1 and len(series) == 1:
        return [(spec_series[0], next(iter(series.values())))]
    out, taken = [], set()
    for entry in sorted(spec_series, key=lambda e: -len(e[0])):
        hits = [s for s, text in legend.items() if s not in taken and s in series
                and (text == entry[0] or text.endswith(entry[0]) or entry[0] in text)]
        if len(hits) != 1:
            raise ValueError(f"legend entry {entry[0]!r}: {len(hits)} matching series ({legend})")
        taken.add(hits[0])
        out.append((entry, series[hits[0]]))
    return out


def extract(pdf=PDF_2014, charts=CHARTS):
    """(frames {file stem: DataFrame(quarter, value)}, manifest list)."""
    import pymupdf

    doc = pymupdf.open(pdf)
    frames, manifest = {}, []
    for chart, (pdf_page, shock, spec) in charts.items():
        page = doc[pdf_page - 1]
        text = page.get_text()
        found = panels(page)
        if len(found) != len(spec):
            raise ValueError(f"Chart {chart}: {len(found)} panels on page {pdf_page}, expected {len(spec)}")
        for (title, units, spec_series), (_, inside, words) in zip(spec, found, strict=True):
            if title.split(") ")[1].split()[0] not in text:
                raise ValueError(f"Chart {chart}: panel title {title!r} not on page {pdf_page}")
            series, legend, axis = extract_panel(inside, words)
            for (_, slug, var, policy), values in _match(spec_series, series, legend):
                stem = f"chart_{chart.replace('.', '_')}_{slug}"
                frames[stem] = pd.DataFrame({"quarter": np.arange(len(values)), "value": values.round(6)})
                manifest.append({"file": f"{stem}.csv", "chart": chart, "panel": title, "units": units,
                                 "shock": shock, "variable": var, "policy": policy, "pdf_page": pdf_page,
                                 "n": len(values), "axis": {k: round(v, 6) for k, v in axis.items()}})
                if stem in EXCLUDE:
                    manifest[-1]["exclude"] = EXCLUDE[stem]
    _flag_duplicates(frames, manifest)
    return frames, manifest


def _flag_duplicates(frames, manifest):
    """Mark series identical (within the extraction precision) to one in another chart, both ways.

    Which copy is wrong can't be told from the drawing; see targets/text_targets.yaml for the resolution.
    """
    for i, a in enumerate(manifest):
        for b in manifest[i + 1:]:
            if a["chart"] == b["chart"]:
                continue
            va, vb = frames[a["file"][:-4]]["value"], frames[b["file"][:-4]]["value"]
            tol = 2 * max(a["axis"]["precision"], b["axis"]["precision"])
            if len(va) == len(vb) and va.abs().max() > 10 * tol and (va - vb).abs().max() <= tol:
                a.setdefault("identical_to", []).append(b["file"])
                b.setdefault("identical_to", []).append(a["file"])


HEADER = """\
# =============================================================================
# Digitised MAS chart targets (IMPLEMENTATION_PLAN.md, P3.1) -- GENERATED by
# `python -m analysis.digitise`; do not edit by hand.
# =============================================================================
# Source: MAS EPG (2014), The Satellite Model of Singapore (SMS): A Technical
# Overview, Charts 5.1-5.6 (one-sigma IRFs) and 6.1 (foreign-demand
# simulation). Method: exact vector paths (PyMuPDF get_drawings); y axis
# calibrated on the tick marks and checked against every printed label.
# quarter = h, 0 = impact / first simulation quarter. Units are the model's:
# "% deviation" for 100*ln levels, "pp difference" for rates and gaps.
# identical_to: numerically identical (within precision) to a series in another chart.
# exclude: kept for reference but not used as a target (reason given).
# =============================================================================
"""


def write(frames, manifest, out=TARGETS_DIR):
    out.mkdir(parents=True, exist_ok=True)
    for stem, df in frames.items():
        df.to_csv(out / f"{stem}.csv", index=False)
    body = yaml.safe_dump({"series": manifest}, sort_keys=False, width=110)
    (out / "charts.yaml").write_text(HEADER + body, encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Extract Charts 5.1-5.6 and 6.1 from the 2014 PDF.")
    parser.add_argument("--pdf", type=Path, default=PDF_2014)
    parser.add_argument("--out", type=Path, default=TARGETS_DIR)
    args = parser.parse_args(argv)
    frames, manifest = extract(args.pdf)
    write(frames, manifest, args.out)
    for m in manifest:
        flag = f"  identical to {', '.join(m['identical_to'])}" if "identical_to" in m else ""
        print(f"{m['file']:42s} {m['variable']:8s} step {m['axis']['step']:<7g} "
              f"resid {m['axis']['tick_residual_pt']:.3f}pt{flag}")
    print(f"{len(frames)} series -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
