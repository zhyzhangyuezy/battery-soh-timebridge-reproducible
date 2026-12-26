"""Train H1 TimeBridge and plain residual MLP using each battery's H8 parameters."""

from __future__ import annotations

import argparse
import importlib.util
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from base_training import (  # noqa: E402
    REFERENCE, fit_base, fit_corrector,
)
from data_sources import (  # noqa: E402
    CS37_ROOT, FEATURE_ROOT, data_path, inspect_data,
)
from terminal_filter import filter_terminal_gap  # noqa: E402
from residual_training import digest, evaluate, load  # noqa: E402
from wavelet_residual import audit_predictions  # noqa: E402

SOURCE = ROOT / "config/h8_reference"
DESTINATION = ROOT / "results/CS2_H1_reuse_H8_params_plain_MLP"
DATASETS = ("CS2_35", "CS2_36", "CS2_37", "CS2_38")
MODELS = ("TimeBridge", "TimeBridge-MLP")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2,
                               allow_nan=False), encoding="utf-8")


def source_for(dataset: str) -> tuple[Path, Path, dict, dict]:
    run = SOURCE / dataset
    config = read_json(run / "run_config.json")
    parameters_path = run / "best_parameters.json"
    params = read_json(parameters_path)["parameters"]
    if (not read_json(run / "completion.json").get("complete")
            or config["dataset"] != dataset or config["history"] != 64
            or config["horizon"] != 8 or config["seeds"] != [2004]
            or config["split"] != [.5, .1, .1, .1, .2]
            or params["seq_len"] != 64 or params["ia_layers"] != 1
            or params["ca_layers"] != 1):
        raise ValueError(f"Unexpected source experiment settings: {run}")
    return run, parameters_path, config, params


def input_for(dataset: str, config: dict) -> tuple[Path, dict]:
    options = SimpleNamespace(reference=REFERENCE, feature_root=FEATURE_ROOT,
                              cs37_root=CS37_ROOT)
    path = data_path(options, dataset)
    _, terminal_audit = filter_terminal_gap(pd.read_csv(path, usecols=["cycle"]))
    provenance = inspect_data(path, terminal_audit["removed_cycles"])
    provenance["automatic_terminal_filter"] = terminal_audit
    if (provenance["sha256"] != config["data_sha256"]
            or provenance["bounds"] != config["bounds"]):
        raise ValueError(f"Input data or boundaries differ from H8 source: {dataset}")
    return path, provenance


def draw_predictions(dataset: str, tables: dict, folder: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 5))
    reference = tables["TimeBridge"]
    ax.plot(reference.cycle, reference.SOH_true, color="#20252a", lw=1.7,
            label="Measured SOH")
    ax.plot(reference.cycle, reference.SOH_pred, color="#477db4", lw=1.25,
            label="TimeBridge")
    ax.plot(reference.cycle, tables["TimeBridge-MLP"].SOH_pred,
            color="#cf5961", lw=1.25, label="TimeBridge + MLP")
    ax.set(xlabel="Cycle", ylabel="SOH", title=dataset)
    ax.grid(alpha=.2)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(folder / "test_predictions.png", dpi=300)
    plt.close(fig)


def draw_metrics(rows: list[dict], folder: Path) -> None:
    frame = pd.DataFrame(rows)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    x = np.arange(len(DATASETS))
    for ax, metric in zip(axes.flat, ("RMSE", "MAE", "MAPE", "R2")):
        values = [[float(frame.loc[(frame.dataset == dataset) &
                                   (frame.model == model), metric].iloc[0])
                   for dataset in DATASETS] for model in MODELS]
        for offset, (model, color) in enumerate(zip(MODELS, ("#477db4", "#cf5961"))):
            bars = ax.bar(x + (offset - .5) * .32, values[offset], width=.3,
                          color=color, label=model)
            ax.bar_label(bars, fmt="%.4f", fontsize=8, padding=3)
        ax.set_xticks(x, DATASETS)
        ax.set_title("$R^2$" if metric == "R2" else metric)
        ax.set_ylim(0, 1.03 if metric == "R2" else max(map(max, values)) * 1.28)
        ax.grid(axis="y", alpha=.17)
        ax.set_axisbelow(True)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="upper center",
               ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, .94))
    fig.savefig(folder / "all_dataset_metrics.png", dpi=300)
    plt.close(fig)


def run_one(dataset: str, module, reference_args: dict, device,
            output: Path) -> list[dict]:
    source_run, parameters_path, config, params = source_for(dataset)
    data_file, provenance = input_for(dataset, config)
    frame = pd.read_csv(data_file)
    excluded = provenance["excluded_cycles"]
    if excluded:
        frame = frame.loc[~frame.cycle.isin(excluded)].reset_index(drop=True)
    bounds = config["bounds"]
    if len(frame) != provenance["accepted_rows"]:
        raise ValueError(f"Accepted row count differs: {dataset}")

    folder = output / dataset
    folder.mkdir(parents=True)
    processor = module.TrainOnlyPreprocessor()
    values = processor.fit_transform(frame, bounds[0])
    args = SimpleNamespace(**{**reference_args, **params, "seed": 2004,
                              "seq_len": 64, "horizon": 1,
                              "epochs": config["full_epochs"],
                              "patience": config["full_patience"],
                              "device": str(device)})
    print(f"{dataset}: fitting H1 TimeBridge", flush=True)
    base, model_config, base_epoch, base_loss, base_history = fit_base(
        module, values, args, bounds, device, args.epochs, args.patience)
    base_hash = digest(base)
    for parameter in base.parameters():
        parameter.requires_grad_(False)
    print(f"{dataset}: fitting plain MLP", flush=True)
    mlp, mlp_epoch, mlp_loss, mlp_history = fit_corrector(
        base, values, args, bounds, device, args.epochs, args.patience)
    if digest(base) != base_hash:
        raise ValueError(f"TimeBridge changed while fitting MLP: {dataset}")

    tables, _ = evaluate(base, mlp, values, frame, 1, bounds[-1], processor, device)
    rows = []
    for name in MODELS:
        table = tables[name]
        audit_predictions(table, frame, 1, bounds[-1])
        table.to_csv(folder / f"{name}_test_predictions.csv", index=False,
                     encoding="utf-8-sig")
        rows.append({"dataset": dataset, "model": name, "seed": 2004,
                     "history": 64, "horizon": 1, "test_points": len(table),
                     **module.metrics(table.SOH_true, table.SOH_pred)})
    torch.save({"model_state_dict": base.state_dict(),
                "model_config": vars(model_config),
                "preprocessing": processor.state(), "best_epoch": base_epoch,
                "bounds": bounds}, folder / "best_timebridge.pt")
    torch.save({"model_state_dict": mlp.state_dict(), "history": 64,
                "horizon": 1, "hidden": params["mlp_hidden"],
                "dropout": params["mlp_dropout"], "best_epoch": mlp_epoch,
                "base_frozen_sha256": base_hash}, folder / "best_mlp.pt")
    pd.DataFrame(base_history).to_csv(folder / "timebridge_training.csv", index=False)
    pd.DataFrame(mlp_history).to_csv(folder / "mlp_training.csv", index=False)
    pd.DataFrame(rows).to_csv(folder / "metrics.csv", index=False,
                              encoding="utf-8-sig")
    draw_predictions(dataset, tables, folder)
    save_json(folder / "run_config.json", {
        "source_H8_run": str(source_run), "source_parameters_file": str(parameters_path),
        "source_parameters_sha256": hashlib.sha256(parameters_path.read_bytes()).hexdigest(),
        "parameters_reused_without_search": params,
        "forecast_horizon_changed_from": 8, "forecast_horizon_changed_to": 1,
        "data": provenance, "split": [.5, .1, .1, .1, .2],
        "base_best_epoch": base_epoch, "mlp_best_epoch": mlp_epoch,
        "base_validation_mse_scaled": base_loss,
        "mlp_validation_mse_scaled": mlp_loss, "device": str(device),
    })
    save_json(folder / "completion.json", {"complete": True, "dataset": dataset})
    print(f"{dataset}: TimeBridge RMSE={rows[0]['RMSE']:.6f}; "
          f"TimeBridge+MLP RMSE={rows[1]['RMSE']:.6f}", flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS,
                        default=list(DATASETS))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--check-only", action="store_true")
    cli = parser.parse_args()
    if len(set(cli.datasets)) != len(cli.datasets):
        parser.error("Duplicate dataset")
    for dataset in cli.datasets:
        _, _, config, _ = source_for(dataset)
        path, _ = input_for(dataset, config)
        print(f"{dataset}: source and data verified: {path}", flush=True)
    if cli.check_only:
        return
    if cli.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    device = torch.device("cuda" if cli.device == "auto" and torch.cuda.is_available()
                          else "cpu" if cli.device == "auto" else cli.device)
    torch.set_num_threads(2)
    reference_args = read_json(REFERENCE / "run_config.json")["arguments"]
    module = load("h1_timebridge_plain_mlp", REFERENCE /
                  "timebridge_backbone.py")
    output = DESTINATION / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True)
    all_rows = []
    for dataset in cli.datasets:
        all_rows.extend(run_one(dataset, module, reference_args, device, output))
        pd.DataFrame(all_rows).to_csv(output / "all_dataset_metrics.csv",
                                      index=False, encoding="utf-8-sig")
    if set(cli.datasets) == set(DATASETS):
        draw_metrics(all_rows, output)
    save_json(output / "completion.json", {"complete": True,
                                            "datasets": cli.datasets,
                                            "models": MODELS})
    print(f"Results: {output}", flush=True)


if __name__ == "__main__":
    main()


SNAPSHOT = ROOT / "src/timebridge_backbone.py"
CONFIG = ROOT / "src/run_config.json"

def extract_main():
    parser = argparse.ArgumentParser(description="Extract CALCE health factors")
    parser.add_argument("--dataset", required=True,
                        choices=("CS2_35", "CS2_36", "CS2_37", "CS2_38"))
    parser.add_argument("--raw-dir", type=Path, required=True,
                        help="Directory containing this cell's CALCE .xls/.xlsx files")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--check-only", action="store_true")
    cli = parser.parse_args()
    if not cli.raw_dir.is_dir():
        parser.error(f"Raw data directory not found: {cli.raw_dir}")
    files = list(cli.raw_dir.rglob("*.xls")) + list(cli.raw_dir.rglob("*.xlsx"))
    if not files:
        parser.error(f"No CALCE workbooks found in {cli.raw_dir}")
    settings = json.loads(CONFIG.read_text(encoding="utf-8"))["arguments"]
    settings["battery"] = cli.dataset
    settings["exclude_cycles"] = []
    if cli.check_only:
        print(f"{cli.dataset}: {len(files)} workbook(s); extraction settings available.")
        return
    spec = importlib.util.spec_from_file_location("paper_feature_extraction", SNAPSHOT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    output = cli.output_dir or ROOT / "outputs/extracted" / cli.dataset
    output.mkdir(parents=True, exist_ok=True)
    arguments = SimpleNamespace(**settings)
    raw = module.load_raw_data(cli.raw_dir, arguments.sheet)
    features = module.extract_features(raw, arguments, output)
    print(f"{cli.dataset}: {len(features)} extracted cycles -> {output / 'health_factors.csv'}")
    print("Compare with data_manifest.json before using these files for paper replication.")

