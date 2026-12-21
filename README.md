# Does the Noise Matter? Class-Level Machine Unlearning Under Different Noise Distributions

Independent research study by Azib Naeem.

## What this is

An empirical study, not a new unlearning algorithm. The two class-level unlearning methods of
Rizwan et al. (2026) — **USI(F)R** (error-maximising noise, then impair + repair) and **DNF**
(raw sampled noise, impair + repair, no noise optimisation) — are reimplemented with the
sampling distribution of the noise tensor exposed as a parameter. Everything else is held
fixed: the architecture, the forget set, the seed, the retain subset, the batch order, the
learning rates and the perturbation magnitude. Seven variance-matched noise families are then
compared across three datasets and three architectures.

The design has a built-in control. In DNF the distribution *is* the mechanism; in USI(F)R it is
only the starting point of a gradient optimisation. If the family matters for DNF but not for
USI(F)R, the error-maximising step is absorbing the difference.

## Layout

```
src/unlearning/     the library: config, data, models, noise, methods, metrics, probes,
                    qualitative, runner, experiments, analysis, viz
scripts/            calibrate.py, run_experiments.py, build_report.py, build_notebook.py
notebooks/          experiments_and_results.ipynb
experiments/        results/ (one JSON per run), figures/, tables/, checkpoints/
report/             main.tex, chapters/, tables/, references.bib
final_submission/   the notebook and the compiled PDF
```

Every run writes a JSON record holding its full configuration, every metric it produced and
the hardware it ran on. All tables and figures are generated from those records by
`scripts/build_report.py`; no number in the report is typed by hand.

## Setup

PyTorch must come from the CUDA index; the remaining packages come from PyPI.

```bash
python -m venv .venv
.venv/Scripts/activate                       # Windows
pip install torch==2.11.0 torchvision==0.26.0 \
    --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

The three datasets download automatically through `torchvision.datasets` on first use
(~370 MB total). A CUDA device is required: the drivers refuse to launch the grid on CPU,
since CPU-only training of 41 models is not a realistic path.

Compiling the report additionally needs a LaTeX distribution with `pdflatex` and `bibtex`
(MiKTeX or TeX Live).

## Running

```bash
python scripts/calibrate.py                   # verify samplers, measure cost, project budget
python scripts/run_experiments.py --stage e2  # one experiment
python scripts/run_experiments.py --stage all # the full grid
python scripts/build_report.py                # tables and figures from the records
python scripts/build_notebook.py              # regenerate the notebook
```

Experiments are **idempotent**: a run whose JSON record already exists is skipped, so an
interrupted sweep resumes where it stopped rather than restarting. Trained models are cached
under `experiments/checkpoints/` and shared across every noise family and method, which is
what keeps the training budget to 41 models rather than one per configuration.

## Reproducibility

Python, NumPy and PyTorch are seeded and deterministic cuDNN algorithms are enabled. The noise
draw uses a generator seeded independently from the data pipeline, so changing the noise family
does not shift the batch sequence — otherwise the comparison between families would be
confounded by a different batch order.

Deterministic cuDNN is slower than the autotuned path. That cost is accepted: the study's
claims rest on paired comparisons between families, which require the non-noise parts of each
run to be bit-identical.

## Noise families

All seven are zero-mean with standard deviation matched to σ, expressed in normalised input
units. Two are rescaled empirically after construction because they cannot meet the target
analytically: `student_t` (clipping at ±4σ removes tail mass) and `structured_lowfreq`
(bilinear upsampling shrinks the variance). `scripts/calibrate.py` verifies the realised
statistics of all seven.

Note that the ±4σ clip the methodology mandates lowers Student-*t*'s realised excess kurtosis
well below its theoretical value, so the measured statistic — not the theoretical one — is
what is reported.

## Known limitations

- **U-LiRA is not run.** It requires training many shadow models per configuration, which is
  out of reach here. The cheaper confidence-based SVM attack is reported instead, and the
  omission is stated in the results chapter rather than papered over.
- **Relearn time is right-censored at 110 epochs**, reported as `>110`, matching how the
  reference paper reports its own ceiling.
- **Gap-to-gold is measured against seed-0 gold standards**, which are shared across noise
  families rather than replicated per seed.
