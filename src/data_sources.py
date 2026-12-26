"""Four-arm CS2_36/37/38 ablation using hyperparameters selected on CS2_35.

A/B use adapted paper parameters; C/D use the standard/chaotic DBO choices.
Every target battery trains new TimeBridge and MLP weights with its own scaler.
No target-battery hyperparameter search is performed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE_RUN = ROOT / "results/CS2_35_chaotic_dbo_ablation_L64_H8/20261127_181348_367411"
REFERENCE = ROOT / "src"
FEATURE_ROOT = ROOT / "data"
CS37_ROOT = ROOT / "data"
OUTPUT_ROOT = ROOT / "results/CS2_35_chaotic_DBO_ablation_transfer_L64_H8"
DATASETS = ("CS2_35", "CS2_36", "CS2_37", "CS2_38")
NAMES = ("Paper-TimeBridge", "Paper-TimeBridge-MLP", "Standard-DBO-MLP", "Chaotic-DBO-MLP")
COLORS = ("#75808B", "#D19737", "#247CB4", "#248E75")
EXTRACTION_KEYS = (
    "sheet", "rated_capacity", "cc_step", "cv_step", "discharge_step",
    "current_threshold", "cutoff_voltage", "cutoff_tolerance", "ic_voltage_step",
    "hampel_window", "hampel_n_sigma", "capacity_mad_epsilon", "exclude_cycles",
    "voltage_min", "voltage_max", "max_abs_current", "max_resistance",
    "max_invalid_fraction", "max_sample_gap", "sample_gap_ratio", "charge_voltage",
    "charge_voltage_tolerance", "cv_end_current", "cv_current_tolerance",
    "voltage_spike_threshold", "spike_return_tolerance", "short_interval_ratio",
    "min_sample_interval", "slope_warning_threshold",
)
EXCLUDED_CYCLES = {"CS2_38": (1067,)}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_extraction(reference, target, dataset):
    left, right = reference["arguments"], target["arguments"]
    differing = [key for key in EXTRACTION_KEYS if left.get(key) != right.get(key)]
    if differing:
        raise ValueError(f"{dataset}: feature extraction settings differ: {differing}")


def data_path(cli, dataset):
    return ROOT / "data" / f"{dataset}.csv"

def inspect_data(path, excluded):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"cycle", "SOH", *(f"HI{i}" for i in range(1, 11))}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing health-factor columns in {path}")
        cycles = []
        source_rows = 0
        removed = {cycle: 0 for cycle in excluded}
        for row in reader:
            source_rows += 1
            cycle_value = float(row["cycle"])
            if not math.isfinite(cycle_value) or not cycle_value.is_integer():
                raise ValueError(f"Invalid cycle in {path}: {row['cycle']}")
            cycle = int(cycle_value)
            if cycle in removed:
                removed[cycle] += 1
                continue
            if not math.isfinite(float(row["SOH"])):
                raise ValueError(f"Nonfinite SOH in {path}, cycle {cycle}")
            cycles.append(cycle)
    if any(count != 1 for count in removed.values()):
        raise ValueError(f"Expected exactly one record for each excluded cycle: {removed}")
    if any(a >= b for a, b in zip(cycles, cycles[1:])):
        raise ValueError(f"Cycles are not strictly increasing in {path}")
    bounds = [int(len(cycles) * fraction) for fraction in (.5, .6, .7, .8)]
    if bounds[0] < 72 or min(b-a for a, b in zip(bounds, bounds[1:])) < 8:
        raise ValueError(f"Insufficient accepted cycles in {path}")
    return {"source": str(path), "sha256": sha256(path), "source_rows": source_rows,
            "accepted_rows": len(cycles), "excluded_cycles": list(excluded),
            "bounds": bounds, "first_cycle": cycles[0], "last_cycle": cycles[-1]}


def prepare(cli):
    source_config = read_json(cli.source_run / "run_config.json")
    completion = read_json(cli.source_run / "completion.json")
    if (not completion.get("complete") or source_config.get("dataset") != "CS2_35"
            or source_config.get("seeds") != [2004]
            or source_config.get("history") != 64 or source_config.get("horizon") != 8
            or source_config.get("split") != [.5, .1, .1, .1, .2]
            or source_config.get("fixed_ia_layers") != 1
            or source_config.get("fixed_ca_layers") != 1):
        raise ValueError("Expected completed CS2_35 four-arm ablation with seed 2004, L64/H8")
    reference_config = read_json(cli.reference / "run_config.json")
    if (reference_config["arguments"].get("epochs") != source_config.get("full_epochs")
            or reference_config["arguments"].get("patience") != source_config.get("full_patience")):
        raise ValueError("Full training epochs/patience differ from the CS2_35 ablation")
    target_configs = {
        "CS2_35": reference_config,
        "CS2_36": read_json(cli.feature_root / "run_config.json"),
        "CS2_37": read_json(cli.cs37_root / "run_config.json"),
        "CS2_38": read_json(cli.feature_root / "run_config.json"),
    }
    parameters = {NAMES[0]: source_config["initial_parameters"]}
    parameters[NAMES[1]] = parameters[NAMES[0]]
    source_files = {}
    for name in NAMES[2:]:
        path = (cli.source_run / "CS2_35/seed_2004/horizon_08" / name
                / "best_parameters.json")
        chosen = read_json(path)
        parameters[name] = chosen["parameters"]
        source_files[name] = {"path": str(path), "sha256": sha256(path),
                              "source_validation_rmse": chosen["validation_rmse"]}
    for name, params in parameters.items():
        if (params.get("seq_len") != 64 or params.get("ia_layers") != 1
                or params.get("ca_layers") != 1 or "mlp_hidden" not in params
                or "mlp_dropout" not in params):
            raise ValueError(f"Unexpected source parameters for {name}")
    datasets = {}
    for dataset in cli.datasets:
        check_extraction(reference_config, target_configs[dataset], dataset)
        datasets[dataset] = inspect_data(data_path(cli, dataset),
                                         EXCLUDED_CYCLES.get(dataset, ()))
        if dataset == "CS2_35" and datasets[dataset]["sha256"] != source_config["data_sha256"]:
            raise ValueError("CS2_35 health factors differ from the original ablation")
    return {"source_run": str(cli.source_run), "source_seed": 2004,
            "source_parameter_files": source_files, "parameters": parameters,
            "reference": str(cli.reference), "datasets": datasets,
            "models": NAMES, "seed": cli.seed, "history": 64, "horizon": 8,
            "split": [.5, .1, .1, .1, .2], "MAPE": "ratio",
            "parameter_transfer_only": True, "target_search": False,
            "independent_weights_and_scalers": True,
            "feature_extraction_settings_verified": EXTRACTION_KEYS}


def metric_plot(metrics, dataset, folder, plt, np):
    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    x = np.arange(len(NAMES))
    for ax, metric in zip(axes.flat, ("RMSE", "MAE", "MAPE", "R2")):
        values = np.asarray([metrics[name][metric] for name in NAMES], dtype=float)
        bars = ax.bar(x, values, color=COLORS, width=.68)
        ax.bar_label(bars, labels=[f"{value:.5f}" for value in values], padding=3,
                     fontsize=9)
        low, high = min(0., float(values.min())), float(values.max())
        span = max(high-low, .001)
        ax.set_ylim(low-.1*span if low < 0 else 0, high+.25*span)
        ax.set(title=metric, xticks=x,
               xticklabels=("Paper TimeBridge", "+ MLP", "+ standard DBO", "+ chaotic DBO"))
        ax.tick_params(axis="x", labelsize=9)
        ax.grid(axis="y", alpha=.15)
        ax.set_axisbelow(True)
    fig.suptitle(dataset)
    fig.tight_layout()
    fig.savefig(folder / "model_performance_comparison.png", dpi=220)
    plt.close(fig)


def run(cli, plan):
    import gc
    import logging
    import sys
    from datetime import datetime
    from types import SimpleNamespace

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import torch

    sys.path.insert(0, str(ROOT / "src"))
    from base_training import fit_base, fit_corrector, test_tables
    from legacy_wavelet_experiment import plot_predictions
    from residual_training import load, dump, digest, ResidualMLP
    from wavelet_residual import audit_predictions

    if cli.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    device = torch.device("cuda" if cli.device == "auto" and torch.cuda.is_available()
                          else "cpu" if cli.device == "auto" else cli.device)
    torch.set_num_threads(2)
    output = (cli.output_dir if cli.output_dir is not None else
              cli.output_root / datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    output.mkdir(parents=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s",
                        handlers=[logging.StreamHandler(),
                                  logging.FileHandler(output / "run.log", encoding="utf-8")])
    log = logging.getLogger("other_cs2_chaotic_dbo_ablation")
    dump(output / "run_config.json", plan)
    reference_config = read_json(cli.reference / "run_config.json")
    m = load("other_cs2_ablation_base",
             cli.reference / "timebridge_backbone.py")
    all_metrics = []
    for dataset in cli.datasets:
        provenance = plan["datasets"][dataset]
        factor_path = Path(provenance["source"])
        if sha256(factor_path) != provenance["sha256"]:
            raise ValueError(f"Source data changed during this run: {factor_path}")
        frame = pd.read_csv(factor_path)
        excluded = provenance["excluded_cycles"]
        if excluded:
            frame = frame.loc[~frame.cycle.isin(excluded)].reset_index(drop=True)
        bounds = provenance["bounds"]
        if len(frame) != provenance["accepted_rows"]:
            raise ValueError(f"Accepted row count changed for {dataset}")
        processor = m.TrainOnlyPreprocessor()
        values = processor.fit_transform(frame, bounds[0])
        folder = output / dataset / f"seed_{cli.seed}/horizon_08"
        folder.mkdir(parents=True)
        dump(folder / "data_provenance.json", provenance)
        tables, metrics = {}, {}
        paper_base = None
        paper_mlp = None
        try:
            # A and B share one fitted backbone, exactly as in the CS2_35 ablation.
            paper_params = plan["parameters"][NAMES[0]]
            paper_args = SimpleNamespace(**{**reference_config["arguments"],
                                            **paper_params, "seed": cli.seed,
                                            "device": str(device), "battery": dataset})
            paper_base, paper_config, base_epoch, base_loss, base_history = fit_base(
                m, values, paper_args, bounds, device, paper_args.epochs, paper_args.patience)
            paper_hash = digest(paper_base)
            paper_mlp, mlp_epoch, mlp_loss, mlp_history = fit_corrector(
                paper_base, values, paper_args, bounds, device,
                paper_args.epochs, paper_args.patience)
            if digest(paper_base) != paper_hash:
                raise ValueError("The paper-parameter backbone changed during MLP fitting")
            tables[NAMES[0]], tables[NAMES[1]] = test_tables(
                paper_base, paper_mlp, values, frame, processor, device)
            states = {
                NAMES[0]: (paper_base, None, paper_config, paper_params,
                           base_epoch, base_loss, base_history, None),
                NAMES[1]: (paper_base, paper_mlp, paper_config, paper_params,
                           base_epoch, base_loss, base_history,
                           (mlp_epoch, mlp_loss, mlp_history)),
            }
            for name in NAMES[2:]:
                params = plan["parameters"][name]
                args = SimpleNamespace(**{**reference_config["arguments"], **params,
                                          "seed": cli.seed, "device": str(device),
                                          "battery": dataset})
                base, config, epoch, loss, history = fit_base(
                    m, values, args, bounds, device, args.epochs, args.patience)
                base_hash = digest(base)
                mlp, correction_epoch, correction_loss, correction_history = fit_corrector(
                    base, values, args, bounds, device, args.epochs, args.patience)
                if digest(base) != base_hash:
                    raise ValueError(f"{name}: backbone changed during MLP fitting")
                _, tables[name] = test_tables(base, mlp, values, frame, processor, device)
                states[name] = (base, mlp, config, params, epoch, loss, history,
                                (correction_epoch, correction_loss, correction_history))

            expected = tables[NAMES[0]][["cycle", "SOH_true"]].to_numpy()
            for name in NAMES:
                table = tables[name]
                audit_predictions(table, frame, 8, bounds[-1])
                np.testing.assert_allclose(table[["cycle", "SOH_true"]].to_numpy(),
                                           expected, atol=0, rtol=0)
                base, mlp, config, params, epoch, loss, history, correction = states[name]
                destination = folder / name
                destination.mkdir()
                table.to_csv(destination / "test_predictions.csv", index=False,
                             encoding="utf-8-sig")
                row = {"dataset": dataset, "seed": cli.seed, "horizon": 8,
                       "model": name, "test_points": len(table),
                       **m.metrics(table.SOH_true, table.SOH_pred)}
                metrics[name] = row
                all_metrics.append(row)
                dump(destination / "metrics.json", row)
                pd.DataFrame(history).to_csv(destination / "base_training_history.csv",
                                             index=False)
                torch.save({"model_state_dict": {key: val.detach().cpu().clone()
                                                  for key, val in base.state_dict().items()},
                            "model_config": vars(config), "parameters": params,
                            "best_epoch": epoch, "validation_mse_scaled": loss,
                            "preprocessing": processor.state(), "bounds": bounds},
                           destination / "best_model.pt")
                if correction is not None:
                    mlp_epoch, mlp_loss, mlp_history = correction
                    pd.DataFrame(mlp_history).to_csv(destination / "mlp_training_history.csv",
                                                     index=False)
                    torch.save({"model_state_dict": {key: val.detach().cpu().clone()
                                                      for key, val in mlp.state_dict().items()},
                                "mlp_hidden": params["mlp_hidden"],
                                "mlp_dropout": params["mlp_dropout"],
                                "best_epoch": mlp_epoch,
                                "validation_mse_scaled": mlp_loss,
                                "base_frozen": True, "bounds": bounds},
                               destination / "best_corrector.pt")
                replay_base = m.build_plain_timebridge(SimpleNamespace(**vars(config)))
                replay_base.load_state_dict(torch.load(destination / "best_model.pt",
                                                       map_location="cpu", weights_only=True)["model_state_dict"])
                replay_base.to(device).eval()
                replay_mlp = None
                if mlp is not None:
                    replay_mlp = ResidualMLP(64, 11, 8, hidden=params["mlp_hidden"],
                                             dropout=params["mlp_dropout"])
                    replay_mlp.load_state_dict(torch.load(destination / "best_corrector.pt",
                                                           map_location="cpu", weights_only=True)["model_state_dict"])
                    replay_mlp.to(device).eval()
                    _, replayed = test_tables(replay_base, replay_mlp, values, frame,
                                              processor, device)
                else:
                    # The baseline is the pure output from the same paper backbone.
                    replayed = test_tables(replay_base, paper_mlp, values, frame,
                                           processor, device)[0]
                np.testing.assert_allclose(replayed.SOH_pred.to_numpy(),
                                           table.SOH_pred.to_numpy(), atol=1e-6, rtol=0)
                dump(destination / "verification.json", {
                    "checkpoint_replayed": True, "prediction_targets_audited": True,
                    "model_weights_retrained_on_target": True,
                    "scaler_fitted_on_target_backbone_train_only": True,
                    "future_test_targets_not_in_model_input": True})
                del replay_base, replay_mlp
                log.info("%s %-20s RMSE=%.6f MAE=%.6f MAPE=%.6f",
                         dataset, name, row["RMSE"], row["MAE"], row["MAPE"])

            plot_predictions(frame, tables, dataset, folder, names=NAMES,
                             colors=COLORS, prediction_linestyle="-")
            metric_plot(metrics, dataset, folder, plt, np)
            pd.DataFrame([metrics[name] for name in NAMES]).to_csv(
                folder / "model_comparison.csv", index=False, encoding="utf-8-sig")
        finally:
            if paper_base is not None:
                del paper_base
            if paper_mlp is not None:
                del paper_mlp
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    pd.DataFrame(all_metrics).to_csv(output / "all_dataset_metrics.csv", index=False,
                                     encoding="utf-8-sig")
    dump(output / "completion.json", {"complete": True, "datasets": list(cli.datasets),
                                      "seed": cli.seed, "output": str(output)})
    log.info("Completed: %s", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", type=Path, default=SOURCE_RUN)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--feature-root", type=Path, default=FEATURE_ROOT)
    parser.add_argument("--cs37-root", type=Path, default=CS37_ROOT)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--output-dir", type=Path,
                        help="Use this exact new directory instead of a timestamped run folder")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--seed", type=int, default=2004)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--prepare-only", action="store_true",
                        help="Validate source files and split without ML dependencies")
    cli = parser.parse_args()
    if len(set(cli.datasets)) != len(cli.datasets):
        parser.error("Duplicate datasets")
    if cli.seed < 0:
        parser.error("Seed must be nonnegative")
    plan = prepare(cli)
    if cli.prepare_only:
        print(json.dumps({"source_run": plan["source_run"],
                          "source_seed": plan["source_seed"],
                          "training_seed": plan["seed"],
                          "datasets": plan["datasets"],
                          "models": plan["models"]}, indent=2, ensure_ascii=False))
    else:
        run(cli, plan)


if __name__ == "__main__":
    main()
