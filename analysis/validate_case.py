"""Recompute the manuscript's KRAS claims from the archived case files.

Run from the repository root:  python3 analysis/validate_case.py
Every printed number is recomputed from the released files; expected values are
the rounded values quoted in the manuscript.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "cases" / "kras_g12d_wt"
WEB_INPUTS = ROOT / "af3_webserver_inputs"

kr = pd.read_csv(CASE / "kras_primary.csv")
kr["gap"] = kr["delta_mutant"] - kr["delta_WT"]
settings = json.loads((CASE / "run_settings.json").read_text())
local = pd.read_csv(CASE / "kras_confirmed_samples.csv")
web_samples = pd.read_csv(CASE / "kras_webserver_samples.csv")

claims: dict[str, tuple[object, object]] = {
    "primary candidates": (len(kr), settings["candidates_primary"]),
    "accepted candidates": (int(kr["improved"].sum()), 2),
    "retained candidates": (int(kr["retained"].sum()), 5),
    "both scores decreased (all 24)": (int(((kr["delta_mutant"] < 0) & (kr["delta_WT"] < 0)).sum()), 8),
    "both scores decreased (other 22)": (int(((kr.loc[~kr["improved"].astype(bool), "delta_mutant"] < 0) &
                                               (kr.loc[~kr["improved"].astype(bool), "delta_WT"] < 0)).sum()), 6),
    "both scores increased": (int(((kr["delta_mutant"] > 0) & (kr["delta_WT"] > 0)).sum()), 7),
    "wild-type score increased": (int((kr["delta_WT"] > 0).sum()), 15),
    "mutant down, wild-type up": (int(((kr["delta_mutant"] < 0) & (kr["delta_WT"] > 0)).sum()), 8),
    "mutant up, wild-type down": (int(((kr["delta_mutant"] > 0) & (kr["delta_WT"] < 0)).sum()), 0),
    "median change in gap (x1000)": (round(float(kr["gap"].median()) * 1000), -166),
    "median change in G12D score (x1000)": (round(float(kr["delta_mutant"].median()) * 1000), -50),
    "median change in wild-type score (x1000)": (round(float(kr["delta_WT"].median()) * 1000), 115),
    "reported binders with two additional seeds": (local["binder"].nunique(), 2),
    "wet-lab binding demonstrated": (False, False),
    "local per-sample rows": (len(local), 60),
    "web-server per-sample rows": (len(web_samples), 40),
}

expected_local = {
    ("KR-1", "primary", "G12D"): "0.892",
    ("KR-1", "primary", "WT"): "0.352",
    ("KR-1", "c610112", "G12D"): "0.892",
    ("KR-1", "c610112", "WT"): "0.419",
    ("KR-1", "c610113", "G12D"): "0.892",
    ("KR-1", "c610113", "WT"): "0.331",
    ("KR-2", "primary", "G12D"): "0.868",
    ("KR-2", "primary", "WT"): "0.494",
    ("KR-2", "c610112", "G12D"): "0.881",
    ("KR-2", "c610112", "WT"): "0.498",
    ("KR-2", "c610113", "G12D"): "0.886",
    ("KR-2", "c610113", "WT"): "0.365",
}
for key, quoted in expected_local.items():
    group = local[(local["binder"] == key[0]) & (local["seed_label"] == key[1]) &
                  (local["target"] == key[2])]
    claims[f"local median {key[0]} {key[1]} {key[2]}"] = (
        f"{group['pair_peptide'].median():.3f}" if len(group) == 5 else f"n={len(group)}",
        quoted,
    )

web_means = web_samples.groupby(["comparison", "role"])["iptm"].agg(["mean", "count"])
expected_web = {
    ("KR-1 G12D", "binder"): "0.896",
    ("KR-1 G12D", "parent"): "0.900",
    ("KR-1 WT", "binder"): "0.382",
    ("KR-1 WT", "parent"): "0.552",
    ("KR-2 G12D", "binder"): "0.890",
    ("KR-2 G12D", "parent"): "0.898",
    ("KR-2 WT", "binder"): "0.384",
    ("KR-2 WT", "parent"): "0.732",
}
for key, quoted in expected_web.items():
    row = web_means.loc[key]
    claims[f"web mean {key[0]} {key[1]}"] = (
        f"{row['mean']:.3f}" if row["count"] == 5 else f"n={int(row['count'])}", quoted)

expected_delta = {
    "KR-1 G12D": "-0.004", "KR-1 WT": "-0.170",
    "KR-2 G12D": "-0.008", "KR-2 WT": "-0.348",
}
for comparison, quoted in expected_delta.items():
    b = web_means.loc[(comparison, "binder"), "mean"]
    p = web_means.loc[(comparison, "parent"), "mean"]
    claims[f"web parent-candidate change {comparison}"] = (f"{b - p:+.3f}", quoted)


def fasta(path: Path) -> str:
    return "".join(line.strip() for line in path.read_text().splitlines()
                   if not line.startswith(">"))


def binder_chain(path: Path) -> str:
    obj = json.loads(path.read_text())
    return obj["sequences"][3]["proteinChain"]["sequence"]


for binder in ("KR-1", "KR-2"):
    child = fasta(CASE / f"{binder}.fasta")
    parent = fasta(CASE / f"{binder}-parent.fasta")
    differences = [i for i, (a, b) in enumerate(zip(parent, child), start=1) if a != b]
    expected_site = 235 if binder == "KR-1" else 185
    claims[f"{binder}: one substitution from immediate parent"] = (differences, [expected_site])
    target = "G12D"
    claims[f"{binder}: binder FASTA matches both web inputs"] = (
        binder_chain(WEB_INPUTS / "binders" / f"{binder}_{target}.json") == child and
        binder_chain(WEB_INPUTS / "binders" / f"{binder}_WT.json") == child,
        True,
    )
    claims[f"{binder}: parent FASTA matches both web inputs"] = (
        binder_chain(WEB_INPUTS / "parents" / f"{binder}-parent_{target}.json") == parent and
        binder_chain(WEB_INPUTS / "parents" / f"{binder}-parent_WT.json") == parent,
        True,
    )

width = max(len(k) for k in claims)
failed = 0
for name, (computed, quoted) in claims.items():
    ok = computed == quoted
    failed += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name.ljust(width)}  computed={computed}  quoted={quoted}")
print(f"\n{len(claims) - failed}/{len(claims)} checks passed")
raise SystemExit(1 if failed else 0)
