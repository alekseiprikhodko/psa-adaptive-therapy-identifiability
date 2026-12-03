# PSA and resistance in the three-population model of adaptive abiraterone therapy

Code, results and manuscript for

> A. Prikhodko. *What serial PSA can and cannot reveal about resistance in the
> three-population model of adaptive abiraterone therapy.* 2026.
> Manuscript: [`paper/main.pdf`](paper/main.pdf).

The paper reproduces the simulations of Zhang, Cunningham, Brown and Gatenby
(*Nature Communications* 8:1816, 2017) from the authors' published code and asks
what PSA measured every four weeks can reveal about a patient's parameters and
time to progression in that model.

## Reproduce

Python 3.11 or later.

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"

pytest                                                # model, integrator and inference checks
python src/experiments/30_zhang_reproduction.py       # Tables 1-2
python src/experiments/31_zhang_information.py        # Figure 2, Tables 3-4
python src/experiments/32_zhang_profiles.py           # Figure 3 (about 40 CPU-minutes)
python src/experiments/33_zhang_forecast.py           # Figure 4, Table 5 (about 6 CPU-hours on 8 processes)
python src/experiments/34_zhang_figures.py            # paper/figures/*.pdf
python src/experiments/35_zhang_numbers.py            # paper/numbers.tex, paper/table_*.tex
cd paper && tectonic main.tex                         # or pdflatex main.tex (twice)
```

The outputs of steps 30-33 are stored in `results/`, so the figures, tables and
manuscript can be rebuilt without rerunning them. Every number in the manuscript
other than values quoted from other papers is a macro in `paper/numbers.tex`,
written by `35_zhang_numbers.py` from the result files.

## Layout

| Path | Content |
|---|---|
| `src/zhang3pop/reference_port.py` | line-by-line Python port of the simulation published with Zhang et al. (2017) |
| `src/zhang3pop/model.py` | the model in continuous time; protocols with decisions at visits |
| `src/zhang3pop/inference.py` | likelihood, sensitivities, Fisher information, detectability |
| `src/zhang3pop/bayes.py` | priors, posterior sampling, forecasts |
| `src/experiments/` | one script per analysis |
| `results/` | outputs the manuscript is built from |
| `paper/` | manuscript source and PDF |

## Source of the model

The model, its parameter values and the reference simulation come from
<https://github.com/cunninghamjj/Integrating-evolutionary-dynamics-into-treatment-of-mCRPC>.
`reference_port.py` is a translation of `Abiraterone_Main.m` and `ESSAnalysis.m`
from that repository, made to check that this implementation reproduces the
published results.

## Licence

Code: MIT (see `LICENSE`). Manuscript text and figures: CC BY 4.0.
