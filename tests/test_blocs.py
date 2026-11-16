"""GPM7 blocs (P3.7-P3.9): membership config, trade weights, bloc gaps, public-source cache."""

import numpy as np
import pandas as pd
import pytest

from data import public_sources
from data.foreign_blocs import (
    aggregate,
    bloc_level,
    hp_gap,
    interpolate_annual,
    one_sided_hp_gap,
    ppp_weights,
    weo_bloc_gap,
)
from data.public_sources import load_blocs
from data.trade_weights import annual, bloc_shares, fixed_weights, nodx_flows, quarterly, rolling_weights


def test_bloc_config_follows_gpm6_and_gpm7():
    spec = load_blocs()
    assert list(spec["blocs"]) == ["US", "EU", "JA", "CH", "EA7", "LA7", "RC7"]
    members = [m for b in spec["blocs"].values() for m in b["members"]]
    assert len(members) == len(set(members)) and "SG" not in members     # Singapore excluded
    assert spec["blocs"]["EA7"]["members"] == ["HK", "IN", "ID", "KR", "MY", "PH", "TW", "TH"]
    assert set(spec["blocs"]["LA7"]["members"]) == {"BR", "CL", "CO", "MX", "PE"}
    assert set(spec["codes"]) == set(members) and all(b["source"] for b in spec["blocs"].values())


def test_annual_keeps_complete_years_only():
    s = pd.Series(1.0, index=pd.period_range("2000-01", "2001-06", freq="M"))
    assert annual(s).to_dict() == {2000: 12.0}


SPEC = {"blocs": {"A": {"members": ["a"]}, "B": {"members": ["b1", "b2"]}}}


def test_bloc_shares_fixed_and_rolling():
    years = pd.Index(range(2000, 2008))
    flows = pd.DataFrame({"a": 1.0, "b1": 1.0, "b2": 2.0}, index=years)
    flows.loc[2000, "b2"] = np.nan                                        # bloc B missing in 2000
    shares = bloc_shares(flows, SPEC)
    assert shares.loc[2000].tolist() == [1.0, 0.0] or np.isnan(shares.loc[2000, "B"])
    assert shares.loc[2003].tolist() == pytest.approx([0.25, 0.75])
    assert fixed_weights(shares, [2001, 2007]).tolist() == pytest.approx([0.25, 0.75])
    roll = rolling_weights(shares, 3)
    assert roll.index.min() == 2000 and roll.loc[2000].tolist() == pytest.approx([0.25, 0.75])  # held back
    q = quarterly(roll, pd.period_range("2003Q1", "2003Q4", freq="Q"))
    assert len(q) == 4 and (q["B"] == roll.loc[2003, "B"]).all()


class FakeBuilder:
    """Minimal Builder: registry rows by group, monthly series by ticker."""

    def __init__(self, rows, series):
        self._rows, self._series = pd.DataFrame(rows), series

    def rows(self, group):
        return self._rows[self._rows["group"] == group]

    def load(self, row):
        return self._series[row["ticker"]]


def test_nodx_imputation_and_eu_scaling():
    idx = pd.period_range("2003-01", "2013-12", freq="M")
    one = lambda v: pd.Series(v, index=idx)        # noqa: E731
    rows = [{"group": "nodx_by_partner", "ticker": "N_US", "partner": "US", "role": "primary"},
            {"group": "nodx_by_partner", "ticker": "N_EU", "partner": "EU", "role": "primary"},
            {"group": "nodx_by_partner", "ticker": "N_PH", "partner": "PH", "role": "primary"},
            {"group": "total_exports_by_partner", "ticker": "X_EZ", "partner": "EU", "role": "primary"},
            {"group": "total_exports_by_partner", "ticker": "X_EU", "partner": "EU", "role": "crosscheck"}]
    series = {"N_US": one(4.0), "N_EU": one(3.0), "N_PH": one(1.0).iloc[:24],
              "X_EZ": one(6.0), "X_EU": one(9.0)}
    exports = pd.DataFrame({"US": 120.0, "EU": 72.0, "PH": 60.0, "BR": 30.0}, index=range(2003, 2014))
    out, notes = nodx_flows(FakeBuilder(rows, series), exports, [2003, 2013])
    assert notes == {"own": ["EU", "US"], "imputed": ["BR", "PH"]}       # PH too short -> imputed
    assert out.loc[2005, "EU"] == pytest.approx(36 * 6 / 9)              # whole-EU NODX scaled to euro area
    ratio = np.mean([48 / 120, 24 / 72])                                 # mean NODX/TX of partners with both
    assert out.loc[2005, "BR"] == pytest.approx(30 * ratio)
    assert out.loc[2005, "PH"] == pytest.approx(60 * ratio)


def _levels():
    idx = pd.period_range("1995Q1", "2014Q4", freq="Q")
    t = np.arange(len(idx))
    return pd.DataFrame({"x": 100 + 0.5 * t, "y": 200 + 1.0 * t + np.sin(t / 3)}, index=idx)


def test_bloc_level_chains_ppp_weighted_growth():
    lv = _levels()
    w = pd.Series({"x": 0.25, "y": 0.75})
    level = bloc_level(lv, w)
    expected = (0.25 * lv["x"].diff() + 0.75 * lv["y"].diff()).dropna()
    np.testing.assert_allclose(level.diff().dropna(), expected)
    assert bloc_level(lv, pd.Series({"x": 1.0})).equals(lv["x"])             # single country = itself
    pw = ppp_weights(pd.DataFrame({"x": [1.0, 3.0], "y": [3.0, 1.0]}, index=[2003, 2004]),
                     {"B": {"members": ["x", "y"]}, "A": {"members": ["x"]}}, [2003, 2004])
    assert pw["B"].tolist() == [0.5, 0.5] and pw["A"].tolist() == [1.0]


def test_gap_methods():
    lv = _levels()["y"]
    two, one = hp_gap(lv), one_sided_hp_gap(lv, min_obs=20)
    assert abs(two.mean()) < 1e-8 and one.iloc[:19].isna().all() and one.notna().sum() == len(lv) - 19
    assert one.iloc[-1] == pytest.approx(two.iloc[-1])                     # same end point
    idx = pd.period_range("2000Q1", "2001Q4", freq="Q")
    q = interpolate_annual(pd.Series([0.0, 4.0], index=[2000, 2001]), idx)
    assert q.loc["2000Q3"] == pytest.approx(0.5) and q.loc["2001Q2"] == pytest.approx(3.5)  # mid-year knots
    assert q.loc["2000Q1"] == q.loc["2000Q2"] == 0.0 and q.loc["2001Q4"] == 4.0   # flat outer half-years
    gaps = pd.DataFrame({"x": [1.0, 1.0, 9.0], "y": [3.0, 3.0, 9.0]}, index=[2000, 2001, 2002])
    g = weo_bloc_gap(gaps, pd.Series({"x": 0.5, "y": 0.5}), idx, last_year=2001)   # 2002 = projection
    assert (g == 2.0).all()


def test_aggregate_fixed_and_time_varying():
    idx = pd.period_range("2000Q1", "2001Q4", freq="Q")
    gaps = {"A": pd.Series(1.0, index=idx), "B": pd.Series(3.0, index=idx)}
    assert (aggregate(gaps, pd.Series({"A": 0.5, "B": 0.5}), idx) == 2.0).all()
    tv = pd.DataFrame({"A": [1.0, 0.0], "B": [0.0, 1.0]}, index=[2000, 2001])
    out = aggregate(gaps, tv, idx)
    assert (out.loc["2000Q1":"2000Q4"] == 1.0).all() and (out.loc["2001Q1":] == 3.0).all()


class FakeHTTP:
    def __init__(self, text):
        self.text, self.calls = text, 0

    def get(self, url, headers=None, timeout=None):
        self.calls += 1
        return self

    def raise_for_status(self):
        pass


def test_public_sources_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(public_sources, "CACHE_DIR", tmp_path)
    http = FakeHTTP("COUNTRY,INDICATOR,TIME_PERIOD,OBS_VALUE\nUSA,PPPSH,2003,20.0\nKOR,PPPSH,2003,1.7\n"
                    "XXX,PPPSH,2003,9.9\n")
    frame = public_sources.weo("ppp_share", http=http)
    assert frame.loc[2003].to_dict() == {"KR": 1.7, "US": 20.0} and http.calls == 1
    public_sources.weo("ppp_share", http=http)                               # cached today: no call
    assert http.calls == 1
    assert public_sources.weo("ppp_share", vintage="latest", http=http).equals(frame)
    with pytest.raises(FileNotFoundError):
        public_sources.weo("ppp_share", vintage="2000-01-01")
    with pytest.raises(FileNotFoundError):
        public_sources.tiva(vintage="latest")


def test_import_weights_within_bloc():
    from data.foreign_blocs import import_weights

    blocs = {"EA7": {"members": ["HK", "IN"]}, "JA": {"members": ["JP"]}}
    w = import_weights(pd.Series({"HK": 0.3, "IN": 0.1, "JA": 0.2}), blocs, {"JP": "JA"})
    assert w["EA7"].to_dict() == pytest.approx({"HK": 0.75, "IN": 0.25}) and w["JA"].tolist() == [1.0]
