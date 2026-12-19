"""Public non-Bloomberg sources for the GPM7 blocs: IMF WEO and OECD TiVA (plan tasks P3.8, P3.9).

- IMF WEO (SDMX, IMF.RES:WEO): PPP shares of world GDP (PPPSH) for the
  within-bloc weights, and output gaps (NGAP_NPGDP, % of potential) for bloc
  gap method (c). Annual; WEO gaps exist only for some advanced economies.
- OECD TiVA 2025 edition (FDVA): Singapore value added in each partner's final
  demand (USD million), the value-added variant of the export weights.

Codes and URLs are in config/blocs.yaml. Cache layout mirrors data.singstat
(git-ignored): data/raw/{weo,tiva}/vintage=YYYY-MM-DD/{name}.parquet + .json.
A dataset is fetched at most once a day; ``vintage="YYYY-MM-DD"`` reads the
newest cached copy at or before that date and ``vintage="latest"`` the newest
copy; both never call the network, so the panel build (data.process_data) stays
offline.

Usage:
    python -m data.public_sources            # fetch WEO PPP shares, WEO gaps and TiVA into the cache
    weo("ppp_share")                         # DataFrame year x country key (cached)
"""

import argparse
import datetime as dt
import io
import json
import sys
from pathlib import Path

import pandas as pd
import requests
import yaml

BLOCS_PATH = Path(__file__).resolve().parent.parent / "config" / "blocs.yaml"
CACHE_DIR = Path(__file__).resolve().parent / "raw"
TIMEOUT_S = 180
CSV_ACCEPT = {"Accept": "application/vnd.sdmx.data+csv;version=1.0.0", "User-Agent": "sms-replication"}


def load_blocs(path=BLOCS_PATH):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _vintages(source):
    root = CACHE_DIR / source
    return sorted(p.name.split("=")[1] for p in root.glob("vintage=*")) if root.exists() else []


def _cached(source, name, vintage=None):
    """Path of the newest cached copy at or before `vintage` (any, if None), or None."""
    days = [v for v in _vintages(source) if vintage is None or v <= vintage]
    for day in reversed(days):
        path = CACHE_DIR / source / f"vintage={day}" / f"{name}.parquet"
        if path.exists():
            return path
    return None


def _store(source, name, frame, meta):
    folder = CACHE_DIR / source / f"vintage={dt.date.today().isoformat()}"
    folder.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(folder / f"{name}.parquet")
    (folder / f"{name}.json").write_text(json.dumps(
        {**meta, "pulled_at": dt.datetime.now().isoformat(timespec="seconds"), "rows": len(frame)}, indent=2))
    return folder / f"{name}.parquet"


def _get_csv(url, http=requests):
    response = http.get(url, headers=CSV_ACCEPT, timeout=TIMEOUT_S)
    response.raise_for_status()
    return pd.read_csv(io.StringIO(response.text))


def _resolve(source, name, vintage, refresh, fetch):
    """Cached parquet path. vintage='YYYY-MM-DD' or 'latest': cache only; None: today's copy, else fetch."""
    if vintage is not None:
        path = _cached(source, name, None if vintage == "latest" else vintage)
        if path is None:
            raise FileNotFoundError(f"{source} {name}: nothing cached (vintage {vintage}); "
                                    f"run python -m data.public_sources")
        return path
    today = CACHE_DIR / source / f"vintage={dt.date.today().isoformat()}" / f"{name}.parquet"
    if today.exists() and not refresh:
        return today
    frame, meta = fetch()
    return _store(source, name, frame, meta)


def _by_country(path, key):
    """Cached long frame -> year x country-key, keeping the countries in config/blocs.yaml."""
    keys = {c[key]: k for k, c in load_blocs()["codes"].items()}
    frame = pd.read_parquet(path)
    frame = frame[frame["code"].isin(keys)].assign(country=lambda d: d["code"].map(keys))
    return frame.pivot(index="year", columns="country", values="value").sort_index()


def weo(indicator, vintage=None, refresh=False, http=requests):
    """WEO indicator ('ppp_share' or 'output_gap') as year x country-key frame."""
    spec = load_blocs()
    code = spec["sources"]["weo"]["indicators"][indicator]

    def fetch():
        countries = "+".join(c["weo"] for c in spec["codes"].values())
        url = f"{spec['sources']['weo']['url']}/{countries}.{code}.A"
        raw = _get_csv(url, http).dropna(subset=["OBS_VALUE"])
        frame = raw[["COUNTRY", "TIME_PERIOD", "OBS_VALUE"]].set_axis(["code", "year", "value"], axis=1)
        return frame, {"url": url, "indicator": code}

    return _by_country(_resolve("weo", code, vintage, refresh, fetch), "weo")


def tiva(vintage=None, refresh=False, http=requests):
    """Singapore value added in partner final demand (USD million), year x country key."""
    spec = load_blocs()["sources"]["tiva"]

    def fetch():
        url = f"{spec['url']}/{spec['key']}?startPeriod=1995"
        raw = _get_csv(url, http)
        frame = raw[["FINAL_DEMAND_AREA", "TIME_PERIOD", "OBS_VALUE"]]
        frame = frame.set_axis(["code", "year", "value"], axis=1)
        return frame, {"url": url}

    return _by_country(_resolve("tiva", "fdva_sgp", vintage, refresh, fetch), "tiva")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Fetch IMF WEO and OECD TiVA series for the GPM7 blocs.")
    parser.add_argument("--refresh", action="store_true", help="fetch again even if cached today")
    args = parser.parse_args(argv)
    for name, frame in (("WEO PPP shares", weo("ppp_share", refresh=args.refresh)),
                        ("WEO output gaps", weo("output_gap", refresh=args.refresh)),
                        ("TiVA FDVA", tiva(refresh=args.refresh))):
        print(f"{name}: {frame.shape[1]} countries, {frame.index.min()}-{frame.index.max()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
