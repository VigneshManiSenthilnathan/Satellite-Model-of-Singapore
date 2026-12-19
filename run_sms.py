"""End-to-end SMS pipeline runner.

Each step is a subcommand; with no step, all steps run in order. Steps not yet
built are stubs that say which plan task implements them. `irf` (P2.8, P2.11)
solves the model at the placeholder parameters under both policy settings,
saves outputs/{run_id}/irf.parquet and prints the README benchmark checks.

Every run writes outputs/{run_id}/meta.json (mode, seed, git commit, config
hashes) -- see "Reproducibility" in IMPLEMENTATION_PLAN.md -- and
steady_states.json (P3.0): steady states computed from the loaded panel, with
HAC intervals, vintage and as_of, which every step uses ahead of
config/calibration.yaml.

Usage:
    python run_sms.py --synthetic            # whole pipeline on synthetic data, no Bloomberg
    python run_sms.py data                   # one step
    python run_sms.py --synthetic --seed 3 estimate
"""

import argparse
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

from data.panel import SYNTHETIC_ENV, load_panel, panel_vintage, synthetic_mode

ROOT = Path(__file__).resolve().parent
CONFIG_DIR = ROOT / "config"
OUTPUT_DIR = ROOT / "outputs"


def step_data(run):
    panel = load_panel(seed=run["seed"])
    panel.to_parquet(run["dir"] / "panel.parquet")
    print(f"[data] panel {panel.index[0]}-{panel.index[-1]}, {panel.shape[1]} series "
          f"({'synthetic' if run['synthetic'] else 'real'})")


def step_irf(run):
    """P2.8 / P2.11: one-sigma IRFs for the 18 shocks under both policy settings, plus the README checks."""
    from analysis.verification import check_benchmarks, check_return_to_baseline
    from model.equations import SMSParams
    from model.irf import irfs, to_long
    from model.solver import solve

    params = SMSParams.load(steady_states=run["steady_states"])
    frames = []
    for policy in ("endogenous", "exogenous"):
        start = time.perf_counter()
        sol = solve(params, policy)
        if not sol.determinate:
            print(f"[irf] {policy}: {sol.bk} ({sol.message})", file=sys.stderr)
            continue
        responses = irfs(sol)
        elapsed = time.perf_counter() - start
        frames.append(to_long(responses).assign(policy=policy))
        back = check_return_to_baseline(sol)
        print(f"[irf] {policy}: BK {sol.bk}, 18 IRFs in {elapsed:.2f}s, "
              f"{sum(ok for _, ok, _ in back)}/{len(back)} return to baseline")
        for shock, ok, worst in back:
            if not ok:
                print(f"      FAIL return to baseline: {shock} ({worst})")
        if policy == "endogenous":
            for name, ok in check_benchmarks(responses):
                print(f"      {'PASS' if ok else 'FAIL'} {name}")
    if frames:
        pd.concat(frames, ignore_index=True).to_parquet(run["dir"] / "irf.parquet")
        print(f"[irf] placeholder parameters (config/placeholder_params.yaml) -> {run['dir']}/irf.parquet")


def compute_steady_states(run):
    """P3.0: steady states from the loaded panel -> outputs/{run_id}/steady_states.json; meta entry."""
    from estimation.steady_states import steady_states
    from model.equations import resolve_steady_states

    ss = steady_states(load_panel(seed=run["seed"]), vintage=panel_vintage(run["seed"]))
    used = resolve_steady_states(ss.values)
    ss.save(run["dir"] / "steady_states.json", used=used)
    run["steady_states"] = ss.values
    print(f"[steady states] vintage {ss.vintage}, {ss.start}-{ss.as_of}: "
          + ", ".join(f"{k} {u['value']:.2f}" for k, u in used.items()))
    return {"file": "steady_states.json", "vintage": ss.vintage, "as_of": str(ss.as_of),
            "start": str(ss.start), "window": ss.window, "used": {k: u["value"] for k, u in used.items()}}


def _stub(task):
    def step(run):
        print(f"[stub] not implemented yet ({task})")
    return step


STEPS = {
    "data": step_data,
    "estimate": _stub("P4"),
    "irf": step_irf,
    "simulate": _stub("P5.9 (engine: model.simulate, P2.10)"),
    "backtest": _stub("P5B"),
    "report": _stub("P6.8"),
}


def _git_commit():
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    except OSError:
        return None
    return out.stdout.strip() or None


def _config_hashes():
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16]
        for p in sorted(CONFIG_DIR.glob("*.yaml"))
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run the SMS pipeline.")
    parser.add_argument("step", nargs="?", choices=list(STEPS), help="run one step (default: all)")
    parser.add_argument("--synthetic", action="store_true",
                        help=f"use synthetic data, no Bloomberg (same as {SYNTHETIC_ENV}=1)")
    parser.add_argument("--seed", type=int, default=0, help="random seed (default 0)")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args(argv)

    if args.synthetic:
        os.environ[SYNTHETIC_ENV] = "1"
    synthetic = synthetic_mode()

    run_id = dt.datetime.now().strftime("%Y%m%d-%H%M%S") + ("-synthetic" if synthetic else "")
    run_dir = args.output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    steps = [args.step] if args.step else list(STEPS)
    meta = {
        "run_id": run_id,
        "synthetic": synthetic,
        "seed": args.seed,
        "steps": steps,
        "git_commit": _git_commit(),
        "config_hashes": _config_hashes(),
        "python": sys.version.split()[0],
        "started_at": dt.datetime.now().isoformat(timespec="seconds"),
    }
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"run {run_id} -> {run_dir}")

    run = {"id": run_id, "dir": run_dir, "seed": args.seed, "synthetic": synthetic, "steady_states": None}
    try:
        meta["steady_states"] = compute_steady_states(run)
    except FileNotFoundError as exc:
        meta["steady_states"] = None
        print(f"[steady states] no panel, using config/calibration.yaml: {exc}", file=sys.stderr)
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    for name in steps:
        try:
            STEPS[name](run)
        except FileNotFoundError as exc:
            print(f"[{name}] {exc}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
