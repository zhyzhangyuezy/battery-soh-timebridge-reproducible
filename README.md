# Battery SOH prediction with TimeBridge and chaotic DBO

Code and processed data for direct eight-step SOH forecasting on CALCE CS2 cells.
The model uses a 64-record history of seven health indicators and observed SOH.
TimeBridge produces the base forecast; an MLP corrects it using historical
statistics, forecast changes, and eight causally available prediction errors.
The optimizer is standard DBO with either uniform or Logistic-chaotic
initialization. **No multi-elite guidance is used in the paper experiment.**

## Contents

- `scripts/run.py`: one command-line entry with `optimize`, `ablation`,
  `baselines`, and `extract` subcommands.
- `src/optimizer_comparison.py`: standard/chaotic DBO comparison and the
  fixed-parameter A/B ablation, using the same SOH pipeline.
- `src/baseline_comparison.py`: fixed-parameter comparison models.
- `src/data_protocol.py`: data checks and optional raw-workbook extraction.
  The archived processed CSVs are the exact paper inputs.
- `src/soh_pipeline.py`, `src/residual_corrector.py`,
  `src/dung_beetle_optimizer.py`: shared model and optimizer logic. Other
  source modules contain the historical TimeBridge and benchmark dependencies.
- `data/`: four unchanged processed CSVs, one per cell.
- `config/`: fixed A/B settings and compact H8 data-integrity references.
- `data_manifest.json`, `DATA.md`: data checksums, provenance, columns,
  chronology, filtering, and extraction notes.
- `results/`: recorded test metrics. Values retain full exported precision;
  MAPE is a fraction, not a percentage. No test metric is used for selection.
- `_tools/tslib_twenty_benchmark/`: pinned Time-Series-Library comparison code.

## Environment and quick checks

Use Python 3.10+ and install PyTorch suitable for your CPU/CUDA environment,
then `python -m pip install -r requirements.txt`. The published experiments
used PyTorch 2.14.1+cpu. Check the data and model construction before training:

```bash
python scripts/run.py optimize --datasets CS2_35 --seeds 2004 --threads 2 --check-only
python scripts/run.py ablation --datasets CS2_35 --seeds 2004 --threads 2 --check-only
python scripts/run.py baselines --datasets CS2_35 --models TCN DLinear TSMixer TimeXer FreTS --threads 2 --check-only
```

Run all cells and seeds (CPU; the DBO search is computationally expensive):

```bash
python -u scripts/run.py optimize --threads 8 --run-dir outputs/dbo_three_seeds
python -u scripts/run.py ablation --threads 8 --run-dir outputs/fixed_ab_128_256
python -u scripts/run.py baselines --models TCN DLinear TSMixer TimeXer FreTS --seed 2004 --threads 8 --run-dir outputs/baselines
```

The DBO command performs 4 cells x 2 methods x 3 seeds x 96 fitness calls,
with independent searches and final refits. Defaults: 8 individuals, 12
generations, 30/6 search epochs/patience, and 100/15 final epochs/patience.
Changing `--threads` or library versions may change exact floating-point
results. Progress appears in stdout, `outputs/dbo_three_seeds/run.log`, and
`outputs/dbo_three_seeds/progress.json`. Existing published metrics are in
`results/`; model checkpoints and raw CALCE workbooks are not distributed.

Some `src/` modules contain historical search variants. They are retained
because the original experiment implementation imports them; the optimizer
command selects only `standard` and `chaotic`, and its settings
record `multi_elite_guidance: false`.

## Attribution

The included TimeBridge source derives from the upstream project by Peiyuan
Liu (`licenses/TimeBridge-MIT-LICENSE`). The pinned Time-Series-Library
comparison sources have their own license and revision metadata in `_tools/`.
No license is asserted here for the study's additional code or CALCE data.
