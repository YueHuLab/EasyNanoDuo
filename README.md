# EasyNanoDuo

Serial gradient consensus for dual-objective protein design.

EasyNanoDuo keeps one sequence variable and differentiates each objective at the
same logits, one after the other. The masked gradients are merged into a single
update direction, hard sequences are evaluated, and an explicit acceptance rule
decides which candidates are kept. The repository contains the gradient collector,
its tests, and one archived design case.

## Installation

```bash
python3 -m pip install -r requirements.txt
```

## Layout

```
easynano_duo/dual_gradient.py       gradient collector (model independent)
tests/test_dual_gradient.py         synthetic checks of the collector
cases/kras_g12d_wt/                 one archived case: KRAS G12D versus wild-type pMHC
analysis/validate_case.py           recomputes the headline numbers of the case
figures/make_kras_figure.py         redraws the case figure from the case table
af3_webserver_inputs/              AlphaFold 3 web server inputs for the designed binders and their parents
```

## Gradient collector

```python
import torch
from easynano_duo import collect_serial_gradients

torch.manual_seed(0)
logits = torch.randn(10, 20, requires_grad=True)         # editable positions x amino acids
mask = torch.ones(10, 20, dtype=torch.bool)               # trainable positions

def objective_a(x):
    loss = -(x ** 2).sum()                                # replace with a real evaluator
    return loss, {}

def objective_b(x):
    loss = (x * torch.linspace(-1, 1, 20)).sum()          # replace with a real evaluator
    return loss, {}

merged, metrics, diagnostic = collect_serial_gradients(
    logits,
    {"a": objective_a, "b": objective_b},
    weights={"a": 1.0, "b": 1.0},
    trainable_mask=mask,
    merge="weighted_mean",                                # or "unit_norm_mean"
)
```

`collect_serial_gradients` evaluates each objective, takes the gradient with
respect to the shared logits, masks frozen positions and releases the graph
before the next objective. It raises if the logits change between evaluations,
if a loss or gradient is not finite, or if the mask is empty. The returned
diagnostic holds the two gradient norms, their cosine, a conflict flag and the
merged-gradient norm.

Two merge rules are implemented:

- `weighted_mean`: `g = (w1 g1 + w2 g2) / (w1 + w2)`, the exact gradient of the
  weighted scalar loss.
- `unit_norm_mean`: `g = (w1 g1/|g1| + w2 g2/|g2|) / (w1 + w2)`, a direction
  heuristic that gives each objective the same weight regardless of gradient
  magnitude.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

The tests check that the weighted mean equals direct autograd on the joint loss,
that the unit-norm mean is scale-invariant and independent of evaluation order,
and that non-finite losses are rejected.

## Case: KRAS G12D versus wild-type pMHC

`cases/kras_g12d_wt/` holds one archived EasyNanoDuo run. The objective was to
retain binding to a G12D peptide–MHC complex while reducing binding to the
wild-type complex. The folder contains the sanitized run configuration, the final
report and summary, the gradient audit log, the primary candidate table, the
per-sample scores for the confirmed candidates and the web-server check, and the
FASTA files of the starting parents, primary hits and confirmed candidates.
“Parent” means the immediate starting sequence of the branch that produced a
candidate; these starting sequences may themselves carry earlier substitutions.

```bash
python3 analysis/validate_case.py      # recomputes local and web-server claims
python3 figures/make_kras_figure.py    # writes figures/kras_case.png and .pdf
```

Results in the case: 24 primary candidates, 2 accepted by the retention-plus-gap
rule, both confirmed on two additional seeds. The two binders are called KR-1 and
KR-2 in the manuscript; the archived files keep their original identifiers
(`en_c0e884af8f` for KR-1 and `en_7af201f642` for KR-2). The archive contains predicted
structures only; no binding, affinity or specificity was measured.

## Scope

The scores in the case are structure-prediction confidences (AF3 ipTM), not
affinities. Candidates in one cohort share parents and are not independent
samples.

## Case files

| File | Content |
|---|---|
| `config_sanitized.json` | Run configuration with local paths removed |
| `FINAL_REPORT.md` | Final report with per-candidate and cross-seed scores |
| `FINAL_SUMMARY.json` | Machine-readable summary of the run |
| `GRADIENT_AUDITS.json` | Per-step gradient norms and cosines |
| `kras_primary.csv` | Primary candidate table (24 candidates) |
| `kras_confirmed_samples.csv` | Five local samples × 2 targets × 3 seeds × 2 binders |
| `kras_webserver_samples.csv` | Five web-server samples × 2 targets × 2 binders × 2 parents |
| `kras_webserver.csv` | Five-sample means and parent–binder changes |
| `en_ad8893349d.fasta` | Immediate parent of KR-1 |
| `en_b8461e2726.fasta` | Immediate parent of KR-2 |
| `PRIMARY_HITS.fasta` | Sequences of the candidates that passed the primary rule |
| `CONFIRMED_CANDIDATES.fasta` | Sequences confirmed on two additional seeds |

## AlphaFold 3 web server inputs and scoring

`af3_webserver_inputs/binders/` holds one input per KRAS binder and target
complex (KR-1 and KR-2 with the G12D and the wild-type peptide-MHC complex).
`af3_webserver_inputs/parents/` holds the same complexes for the immediate
parent sequences. Each JSON describes one four-chain complex: HLA,
β2-microglobulin, peptide and binder.

The reported score is `chain_pair_iptm` between the binder chain and the peptide
chain, not the global complex ipTM. Local per-seed values are **medians** of five
samples; the independent web-server values are **means** of five samples.
`kras_confirmed_samples.csv` and `kras_webserver_samples.csv` contain the
per-sample values, and `kras_webserver.csv` contains the parent–binder summary.

## Citation

If you use EasyNanoDuo, please cite the manuscript describing it:

> Hu, Y., Huang, B., Wang, J. & Liu, Y. EasyNanoDuo: gradient consensus for
> multi-objective protein design. *Preprint* (2026).

## License

Released under the [MIT License](LICENSE).
