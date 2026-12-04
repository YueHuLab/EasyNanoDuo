"""Reproduce the candidate-summary panels (Fig. 2a-c) from the KRAS case table.

Run from the repository root:  python3 figures/make_kras_figure.py
Output: figures/kras_case.png and figures/kras_case.pdf
"""
from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Polygon

ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "cases" / "kras_g12d_wt"
OUT = Path(__file__).resolve().parent

BLUE, VERM, GREEN, GREY, INK = "#0072B2", "#D55E00", "#009E73", "#B5B5B5", "#1A1A1A"
mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
    "legend.fontsize": 6, "axes.linewidth": 0.5, "axes.spines.top": False,
    "axes.spines.right": False, "pdf.fonttype": 42,
})

kr = pd.read_csv(CASE / "kras_primary.csv")
kr["gap"] = kr["delta_mutant"] - kr["delta_WT"]
ok = kr["improved"].astype(bool)
seed = {"KR-1": ([0.892, 0.892, 0.892], [0.352, 0.419, 0.331]),
        "KR-2": ([0.868, 0.881, 0.886], [0.494, 0.498, 0.365])}

fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3), layout="constrained")
a, b, c = axes

a.add_patch(Polygon([[-0.03, -0.40], [-0.03, -0.07], [0.01, -0.03],
                     [0.10, -0.03], [0.10, -0.40]], closed=True,
                    facecolor=GREEN, alpha=0.14, edgecolor="none"))
a.plot([-0.65, 0.10], [-0.65, 0.10], color=INK, lw=0.5, ls=(0, (2, 2)))
a.axhline(0, color="#C8C8C8", lw=0.4); a.axvline(0, color="#C8C8C8", lw=0.4)
a.scatter(kr.loc[~ok, "delta_mutant"], kr.loc[~ok, "delta_WT"], s=16, color=GREY,
          edgecolor="white", linewidth=0.4, label="not accepted (22)")
a.scatter(kr.loc[ok, "delta_mutant"], kr.loc[ok, "delta_WT"], s=42, marker="*", color=VERM,
          edgecolor="white", linewidth=0.4, label="accepted (2)")
a.set_xlim(-0.65, 0.12); a.set_ylim(-0.40, 0.36)
a.set_xlabel("$\\Delta$ G12D score"); a.set_ylabel("$\\Delta$ wild-type score")
a.legend(loc="lower left", fontsize=5.5)
a.set_title("a", loc="left", fontweight="bold")

o = kr.sort_values("gap").reset_index(drop=True)
b.bar(np.arange(len(o)), o["gap"], color=[VERM if v else GREY for v in o["improved"]], width=0.8)
b.axhline(0, color=INK, lw=0.5)
b.axhline(kr["gap"].median(), color=BLUE, lw=0.6, ls=(0, (2, 2)))
b.set_ylim(-0.42, 0.16)
b.set_xlabel("Candidates ranked by change in gap"); b.set_ylabel("Change in gap")
b.set_title("b", loc="left", fontweight="bold")

x = np.arange(3)
for name, (g, w) in seed.items():
    dx = -0.09 if name == "KR-1" else 0.09
    c.plot(x + dx, g, "-o", color=BLUE, ms=3.6, label="G12D pMHC" if dx < 0 else None)
    c.plot(x + dx, w, "--s", color=VERM, ms=3.2, mfc="white", label="wild-type pMHC" if dx < 0 else None)
c.axhline(0.75, color="#909090", lw=0.5, ls=(0, (1, 2)))
c.set_xticks(x); c.set_xticklabels(["Primary", "610112", "610113"])
c.set_ylim(0.28, 0.96)
c.set_xlabel("Independent seed"); c.set_ylabel("Interface ipTM")
c.legend(loc="center left", fontsize=5.5)
c.set_title("c", loc="left", fontweight="bold")

fig.savefig(OUT / "kras_case.png", dpi=600, bbox_inches="tight")
fig.savefig(OUT / "kras_case.pdf", bbox_inches="tight")
print(f"{len(kr)} candidates; {int(ok.sum())} accepted; median gap {kr['gap'].median():.3f}")
