"""Vector chart extraction (P3.1): axis calibration, a synthetic PDF chart, and the committed targets."""

import numpy as np
import pandas as pd
import pytest

from analysis import digitise
from analysis.digitise import calibrate_axis, excel_round, nice_steps


def test_excel_round_is_half_away_from_zero():
    assert excel_round(-0.0005, 3) == -0.001 and excel_round(0.0015, 3) == 0.002
    assert excel_round(0.125, 2) == 0.13 and round(0.125, 2) == 0.12              # Python: half to even


def test_nice_steps_closest_first():
    assert nice_steps(0.00057)[0] == pytest.approx(0.0005)
    assert nice_steps(0.79)[0] == pytest.approx(0.8)
    assert pytest.approx(0.4) in nice_steps(0.37)[:2]


def test_calibrate_axis_with_rounded_labels():
    ticks = 600 - 22.6 * np.arange(6)                         # y grows downwards
    labels = [(t + 0.4, x) for t, x in zip(ticks, ["-0.001", "0.000", "0.001", "0.001", "0.002", "0.002"],
                                           strict=True)]
    slope, intercept, info = calibrate_axis(ticks, labels)
    assert info["step"] == pytest.approx(0.0005) and info["min"] == pytest.approx(-0.0005)
    assert slope * ticks[1] + intercept == pytest.approx(0.0, abs=1e-12)
    assert info["labels_checked"] == 6 and info["tick_residual_pt"] < 1e-9


def test_calibrate_axis_rejects_bad_input():
    ticks = 500 - 20 * np.arange(5)
    with pytest.raises(ValueError, match="evenly"):
        calibrate_axis(np.r_[ticks[:-1], ticks[-1] - 3], [(t, "0") for t in ticks])
    with pytest.raises(ValueError, match="no nice axis step"):
        bad = ["0.0", "0.1", "0.2", "0.7", "0.4"]
        calibrate_axis(ticks, list(zip(ticks, bad, strict=True)))


def _synthetic_chart(path, values_a, values_b):
    """One panel drawn like the MAS charts: frame, white plot, ticks, labels, two series + legend."""
    pymupdf = pytest.importorskip("pymupdf")
    doc = pymupdf.open()
    page = doc.new_page()
    blue, red = (0, 0, 0.745), (0.745, 0.294, 0.282)
    plot = pymupdf.Rect(120, 100, 280, 220)
    shape = page.new_shape()
    shape.draw_rect(pymupdf.Rect(90, 90, 300, 240))
    shape.finish(color=blue, width=0.7)
    shape.draw_rect(plot)
    shape.finish(color=None, fill=(1, 1, 1))
    tick_values = np.arange(-0.4, 0.81, 0.4)                 # -0.4, 0, 0.4, 0.8
    y_of = {v: plot.y1 - (v + 0.4) / 1.2 * plot.height for v in tick_values}
    for y in y_of.values():
        shape.draw_line((plot.x0 - 3, y), (plot.x0, y))
    shape.finish(color=(0, 0, 0), width=0.7)
    for values, colour, dashes in ((values_a, blue, None), (values_b, red, "[3 2] 0")):
        xs = plot.x0 + np.arange(len(values)) * plot.width / (len(values) - 1)
        ys = plot.y1 - (np.asarray(values) + 0.4) / 1.2 * plot.height
        shape.draw_polyline(list(zip(xs, ys, strict=True)))
        shape.finish(color=colour, width=1.4, dashes=dashes, closePath=False)
    shape.commit()
    for colour, dashes, legend_y in ((blue, None, 150), (red, "[3 2] 0", 165)):    # one path each, as in PDF
        page.draw_line((200, legend_y), (220, legend_y), color=colour, width=1.4, dashes=dashes)
    for v, y in y_of.items():
        page.insert_text((96, y + 2.5), f"{v:.1f}", fontsize=7)
    page.insert_text((224, 152.5), "S$NEER", fontsize=7)
    page.insert_text((224, 167.5), "S$REER", fontsize=7)
    doc.save(path)
    return pymupdf.open(path)


def test_extract_panel_on_synthetic_pdf(tmp_path):
    a = 0.5 * np.exp(-0.3 * np.arange(41))
    b = -0.3 * np.cos(np.arange(41) / 3) * np.exp(-0.1 * np.arange(41))
    doc = _synthetic_chart(tmp_path / "chart.pdf", a, b)
    (_, inside, words), = digitise.panels(doc[0])
    series, legend, axis = digitise.extract_panel(inside, words)
    assert axis["step"] == pytest.approx(0.4) and axis["labels_checked"] == 4
    assert sorted(legend.values()) == ["S$NEER", "S$REER"]
    spec = [("S$NEER", "sneer", "LS", "endogenous"), ("S$REER", "sreer", "LZ", "endogenous")]
    got = {entry[1]: v for entry, v in digitise._match(spec, series, legend)}
    np.testing.assert_allclose(got["sneer"], a, atol=2e-3)       # tolerance: the PDF's coordinate rounding
    np.testing.assert_allclose(got["sreer"], b, atol=2e-3)


def test_committed_targets_reproduce_from_pdf():
    pytest.importorskip("pymupdf")
    if not digitise.PDF_2014.exists():
        pytest.skip("2014 PDF not in resources/")
    frames, manifest = digitise.extract()
    assert len(frames) == 33 and all(m["n"] == 41 for m in manifest)
    for stem, df in frames.items():
        pd.testing.assert_frame_equal(df, pd.read_csv(digitise.TARGETS_DIR / f"{stem}.csv"))
    flagged = {m["file"] for m in manifest if "identical_to" in m}
    assert flagged == {f"chart_5_{c}_{s}.csv" for c in (1, 2) for s in ("sneer", "sreer")}
    assert {m["file"] for m in manifest if "exclude" in m} == {"chart_5_1_sneer.csv", "chart_5_1_sreer.csv"}
