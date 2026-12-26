"""Retrain TimeBridge + plain MLP after removing three selected original HIs.

Reuses each cell's saved 2026-12-14 DBO hyperparameters. Both networks are
retrained with seven HIs plus observed SOH. Chronological 50/10/10/10/20;
L64, H8, seed 2004. No fresh search, slope features or output error feedback.
Defaults to removing HI2/HI6/HI7; --drop-features selects another triple.
Optional HI11/HI12 append exported IC peak width and CC-voltage kurtosis.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from data_protocol import (
    DATASETS, REFERENCE, ROOT, SOURCE, input_for, read_json, save_json, source_for,
)
from base_training import corrector_learning_rate, fit_base
from residual_training import (
    ResidualMLP, build_samples, digest, evaluate, forecast_origins, load, seed_all,
)
from wavelet_residual import audit_predictions

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


HISTORY, HORIZON, SEED = 64, 8, 2004
ALL_FEATURES = [f"HI{i}" for i in range(1, 11)]
DROPPED = ["HI2", "HI6", "HI7"]
RETAINED = [name for name in ALL_FEATURES if name not in DROPPED]
ALGORITHMS = ("Standard-DBO-MLP", "Chaotic-DBO-MLP")
EXTRA_FEATURES = ("HI11", "HI12")
OUTPUT_ROOT = ROOT / "results/CS2_H8_DBO_drop_HI2_HI6_HI7"
LOG = logging.getLogger("drop_health_factors")


def configure_module(module, channels):
    def config_for(args, horizon, model_name):
        config = module.config_for(args, horizon, model_name)
        config.enc_in = channels
        return config

    return SimpleNamespace(config_for=config_for,
                           build_plain_timebridge=module.build_plain_timebridge,
                           BlockWindows=module.BlockWindows,
                           forecast_blocks=module.forecast_blocks)


def fit_plain_corrector(base, values, args, bounds, device, epochs, patience, folder):
    """Ordinary residual MLP with the actual number of retained channels."""
    base.eval().requires_grad_(False)
    origins = np.arange(bounds[1], bounds[2] - HORIZON + 1, dtype=int)
    select = np.arange(bounds[2], bounds[3], HORIZON, dtype=int)
    bfit = forecast_origins(base, values, origins, HISTORY, device)
    bval = forecast_origins(base, values, select, HISTORY, device)
    x, y, _, fit_audit = build_samples(values, origins, HISTORY, HORIZON, bfit, bounds[2])
    vx, vy, mask, val_audit = build_samples(values, select, HISTORY, HORIZON, bval, bounds[3])
    assert fit_audit.target_row.min() >= bounds[1]
    assert fit_audit.target_row.max() < bounds[2] <= val_audit.target_row.min()
    assert val_audit.target_row.max() < bounds[3]
    fit_audit.to_csv(folder / "residual_training_samples.csv", index=False)
    val_audit.to_csv(folder / "residual_validation_samples.csv", index=False)
    seed_all(SEED)
    model = ResidualMLP(HISTORY, values.shape[-1], HORIZON,
                         hidden=args.mlp_hidden, dropout=args.mlp_dropout).to(device)
    loader = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(bfit),
                                      torch.from_numpy(y - bfit)),
                        batch_size=args.batch_size, shuffle=True, num_workers=0,
                        generator=torch.Generator().manual_seed(SEED))
    vx, vb, vy, mask = (torch.from_numpy(a).to(device) for a in (vx, bval, vy, mask))
    optimizer = torch.optim.AdamW(model.parameters(), lr=corrector_learning_rate(args),
                                  weight_decay=args.weight_decay)

    def validate():
        model.eval()
        with torch.no_grad():
            error = vb + model(vx, vb) - vy
            return float((error.square() * mask).sum() / mask.sum())

    history = [{"epoch": 0, "eligible": False, "train_residual_mse": None,
                "validation_mse_scaled": validate()}]
    best, best_epoch, state, stale = np.inf, None, None, 0
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.
        for windows, baseline, target in loader:
            windows, baseline, target = (a.to(device) for a in (windows, baseline, target))
            optimizer.zero_grad(set_to_none=True)
            loss = (model(windows, baseline) - target).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite residual MLP loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            total += float(loss.item()) * len(windows)
        validation = validate()
        history.append({"epoch": epoch, "eligible": True,
                        "train_residual_mse": total / len(x), "validation_mse_scaled": validation})
        if np.isfinite(validation) and validation < best:
            best, best_epoch, stale = validation, epoch, 0
            state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
        if epoch == 1 or epoch % 10 == 0 or stale >= patience:
            LOG.info("MLP epoch=%d best_epoch=%s validation_MSE=%.8f", epoch, best_epoch, validation)
        if stale >= patience:
            break
    if state is None:
        raise FloatingPointError("No trained MLP checkpoint")
    model.load_state_dict(state)
    return model.eval(), best_epoch, float(best), history


def plot_predictions(dataset, tables, output):
    fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    reference = tables["10 HIs + SOH"]
    ax.plot(reference.cycle, reference.SOH_true, color="#202428", lw=1.6, label="Measured SOH")
    colors = ("#92999f", "#2878b5", "#c54e56") if len(tables) == 3 else ("#2878b5", "#c54e56")
    for (label, table), color in zip(tables.items(), colors):
        ax.plot(table.cycle, table.SOH_pred, color=color, lw=1.2, label=label)
    ax.set(title=dataset, xlabel="Cycle", ylabel="SOH")
    ax.legend(frameon=False)
    ax.grid(alpha=.2)
    fig.savefig(output / "prediction_comparison.png", dpi=300)
    plt.close(fig)


def plot_metrics(rows, output):
    data = pd.DataFrame(rows)
    selected = data.loc[data.model.eq("TimeBridge + MLP")]
    for optimizer, group in selected.groupby("optimizer", sort=False):
        datasets = group.dataset.drop_duplicates().tolist()
        counts = [count for count in (10, 7, len(RETAINED))
                  if count in group.health_factors.unique()]
        counts = list(dict.fromkeys(counts))
        colors = ("#92999f", "#2878b5", "#c54e56") if len(counts) == 3 else ("#2878b5", "#c54e56")
        x, width = np.arange(len(datasets)), .8 / len(counts)
        fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), layout="constrained")
        for ax, metric in zip(axes.flat, ("RMSE", "MAE", "MAPE", "R2")):
            for index, (count, color) in enumerate(zip(counts, colors)):
                part = group.loc[group.health_factors.eq(count)].set_index("dataset")
                bars = ax.bar(x + (index - (len(counts) - 1) / 2) * width, part.loc[datasets, metric], width,
                              color=color, label=f"{count} HIs + SOH")
                ax.bar_label(bars, fmt="%.4f", fontsize=8, padding=3)
            ax.set(title=metric, xticks=x, xticklabels=datasets)
            ax.grid(axis="y", alpha=.2)
            ax.set_axisbelow(True)
            ax.margins(y=.15)
        fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="outside upper center",
                   ncol=len(counts), frameon=False)
        fig.savefig(output / f"{optimizer}_performance_comparison.png", dpi=300)
        plt.close(fig)


def run_one(dataset, optimizer, cli, device, output):
    run, _, source_config, _ = source_for(dataset)
    data_path, provenance = input_for(dataset, source_config)
    source = run / dataset / "seed_2004/horizon_08" / optimizer
    parameters = read_json(source / "best_parameters.json")["parameters"]
    module = load(f"drop_HIs_{dataset}_{optimizer.replace('-', '_')}",
                  REFERENCE / "timebridge_backbone.py")
    frame = pd.read_csv(data_path)
    frame = frame.loc[~frame.cycle.isin(provenance["excluded_cycles"])].reset_index(drop=True)
    assert frame.cycle.is_monotonic_increasing and frame.cycle.is_unique
    bounds = source_config["bounds"]
    checkpoint = torch.load(source / "best_model.pt", map_location="cpu", weights_only=True)
    old_mlp_checkpoint = torch.load(source / "best_corrector.pt", map_location="cpu", weights_only=True)

    module.FEATURES = ALL_FEATURES.copy()
    old_processor = module.TrainOnlyPreprocessor()
    old_values = old_processor.fit_transform(frame.iloc[:bounds[-1]], bounds[0])
    for key in ("mean", "std", "fill"):
        np.testing.assert_allclose(old_processor.state()[key], checkpoint["preprocessing"][key],
                                   rtol=1e-10, atol=1e-12)
    working_frame = frame.copy()
    extra_metadata = None
    if cli.extra_features:
        extra_folder = cli.extra_factor_root / dataset
        extra_path = extra_folder / "health_factors.csv"
        extra_metadata = read_json(extra_folder / "peak_feature_metadata.json")
        if (hashlib.sha256(extra_path.read_bytes()).hexdigest() != extra_metadata["output_sha256"]
                or extra_metadata["identity"]["original_health_factors_sha256"] != provenance["sha256"]
                or extra_metadata["bounds"] != bounds
                or extra_metadata["dataset"] != dataset):
            raise ValueError(f"{dataset}: added factor provenance differs")
        exported = pd.read_csv(extra_path)
        np.testing.assert_array_equal(exported.cycle, frame.cycle)
        np.testing.assert_allclose(exported.SOH, frame.SOH, rtol=0, atol=1e-12)
        working_frame[cli.extra_features] = exported[cli.extra_features].to_numpy()
    retained_frame = working_frame[["cycle", *RETAINED, "SOH"]].copy()
    module.FEATURES = RETAINED.copy()
    processor = module.TrainOnlyPreprocessor()
    values = processor.fit_transform(retained_frame.iloc[:bounds[-1]], bounds[0])
    columns = [*RETAINED, "SOH"]
    shared = [name for name in columns if name not in cli.extra_features]
    indices = [[*ALL_FEATURES, "SOH"].index(name) for name in shared]
    new_indices = [columns.index(name) for name in shared]
    np.testing.assert_array_equal(values[:, new_indices], old_values[:, indices])
    assert not set(DROPPED) & set(processor.state()["columns"])
    assert values.shape[-1] == len(columns)
    args = SimpleNamespace(**{**read_json(REFERENCE / "run_config.json")["arguments"],
                              **parameters, "seed": SEED, "horizon": HORIZON,
                              "device": str(device)})
    adapter = configure_module(module, len(columns))
    model_config = adapter.config_for(args, HORIZON, "TimeBridge-Original")
    model_config.attn_dropout = args.attn_dropout
    if cli.check_only:
        seed_all(SEED)
        base = module.build_plain_timebridge(model_config).to(device).eval()
        mlp = ResidualMLP(HISTORY, len(columns), HORIZON,
                           hidden=args.mlp_hidden, dropout=args.mlp_dropout).to(device).eval()
        observed = torch.from_numpy(values[:HISTORY][None]).to(device)
        with torch.inference_mode():
            prediction = base(observed, None, None, None)
            correction = mlp(observed, prediction[..., -1])
        assert prediction.shape == (1, HORIZON, len(columns))
        assert correction.shape == (1, HORIZON) and torch.isfinite(correction).all()
        changed = retained_frame.copy()
        changed.loc[bounds[-1]:, [*RETAINED, "SOH"]] += 100.
        probe = module.TrainOnlyPreprocessor()
        perturbed = probe.fit_transform(changed, bounds[0])
        np.testing.assert_array_equal(perturbed[:bounds[-1]], values)
        print(f"{dataset} {optimizer}: input {observed.shape}; output {prediction.shape}; "
              f"MLP inputs={mlp.net[0].in_features}; data/channel/future checks passed", flush=True)
        return []

    folder = output / dataset / optimizer
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "completion.json").is_file():
        if read_json(folder / "completion.json").get("complete"):
            return pd.read_csv(folder / "metrics.csv").to_dict("records")
    epochs = cli.epochs or source_config["full_epochs"]
    patience = cli.patience or source_config["full_patience"]
    scaler = processor.state()
    save_json(folder / "run_config.json", {
        "dataset": dataset, "optimizer": optimizer, "source_run": str(source),
        "data": provenance, "parameters_reused_without_search": parameters,
        "removed_features": DROPPED, "retained_features": RETAINED,
        "input_columns": columns, "input_channels": len(columns),
        "MLP_input_features": 10 * len(columns) + HORIZON,
        "added_features": cli.extra_features, "extra_feature_provenance": extra_metadata,
        "history": HISTORY, "horizon": HORIZON, "seed": SEED,
        "split": [.5, .1, .1, .1, .2], "bounds": bounds, "scaler": scaler,
        "epochs": epochs, "patience": patience, "MLP_training_loss": "MSE",
        "MLP_epoch_zero_selectable": False, "slope_features": False, "residual_feedback": False,
        "base_retrained": True, "MLP_retrained": True,
        "IC_voltage_step_V": .005, "new_health_factor_cleaning": False,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    })
    save_json(folder / "progress.json", {"stage": "TimeBridge_training", "dataset": dataset})
    LOG.info("%s %s TimeBridge training START | input_channels=%d | max_epochs=%d | patience=%d",
             dataset, optimizer, len(columns), epochs, patience)
    base, config, base_epoch, base_loss, base_history = fit_base(
        adapter, values, args, bounds, device, epochs, patience)
    LOG.info("%s TimeBridge trained %d epochs; selected epoch %d", dataset, len(base_history), base_epoch)
    pd.DataFrame(base_history).to_csv(folder / "base_training_history.csv", index=False)
    torch.save({"model_state_dict": {k: v.detach().cpu() for k, v in base.state_dict().items()},
                "model_config": vars(config), "preprocessing": scaler, "bounds": bounds,
                "parameters": parameters, "best_epoch": base_epoch, "input_columns": columns},
               folder / "best_model.pt")
    base_hash = digest(base)
    save_json(folder / "progress.json", {"stage": "MLP_training", "dataset": dataset})
    mlp, mlp_epoch, mlp_loss, mlp_history = fit_plain_corrector(
        base, values, args, bounds, device, epochs, patience, folder)
    assert digest(base) == base_hash and mlp_epoch >= 1
    pd.DataFrame(mlp_history).to_csv(folder / "mlp_training_history.csv", index=False)
    torch.save({"model_state_dict": {k: v.detach().cpu() for k, v in mlp.state_dict().items()},
                "history": HISTORY, "horizon": HORIZON, "channels": len(columns),
                "hidden": args.mlp_hidden, "dropout": args.mlp_dropout,
                "best_epoch": mlp_epoch, "base_frozen_sha256": base_hash,
                "input_columns": columns}, folder / "best_corrector.pt")
    save_json(folder / "validation.json", {
        "TimeBridge_selected_epoch": base_epoch, "MLP_selected_epoch": mlp_epoch,
        "TimeBridge_selection_RMSE": float(np.sqrt(base_loss) * processor.std[-1]),
        "MLP_selection_RMSE": float(np.sqrt(mlp_loss) * processor.std[-1]),
        "archived_full_feature_MLP_selected_epoch": old_mlp_checkpoint["best_epoch"],
    })

    module.FEATURES = RETAINED.copy()
    full_values = processor.fit_transform(retained_frame, bounds[0])
    np.testing.assert_array_equal(full_values[:bounds[-1]], values)
    assert processor.state() == scaler
    reduced_tables, components = evaluate(base, mlp, full_values, retained_frame,
                                          HORIZON, bounds[-1], processor, device)
    module.FEATURES = ALL_FEATURES.copy()
    old_full_values = old_processor.fit_transform(frame, bounds[0])
    np.testing.assert_array_equal(old_full_values[:bounds[-1]], old_values)
    old_base = module.build_plain_timebridge(SimpleNamespace(**checkpoint["model_config"]))
    old_base.load_state_dict(checkpoint["model_state_dict"])
    old_base.to(device).eval()
    old_mlp = ResidualMLP(HISTORY, len(ALL_FEATURES) + 1, HORIZON,
                           hidden=args.mlp_hidden, dropout=args.mlp_dropout)
    old_mlp.load_state_dict(old_mlp_checkpoint["model_state_dict"])
    old_mlp.to(device).eval()
    old_tables, _ = evaluate(old_base, old_mlp, old_full_values, frame,
                             HORIZON, bounds[-1], old_processor, device)
    archived = pd.read_csv(source / "test_predictions.csv")
    np.testing.assert_array_equal(old_tables["TimeBridge-MLP"].cycle, archived.cycle)
    np.testing.assert_allclose(old_tables["TimeBridge-MLP"].SOH_pred, archived.SOH_pred, rtol=0, atol=1e-6)
    rows = []
    for count, tables in ((10, old_tables), (len(RETAINED), reduced_tables)):
        for name, table in tables.items():
            audit_predictions(table, frame, HORIZON, bounds[-1])
            table.to_csv(folder / f"HI{count}_{name}_test_predictions.csv", index=False, encoding="utf-8-sig")
            rows.append({"dataset": dataset, "optimizer": optimizer, "health_factors": count,
                         "input_channels": count + 1, "model": name.replace("-MLP", " + MLP"),
                         "seed": SEED, "points": len(table),
                         **module.metrics(table.SOH_true, table.SOH_pred)})
    components.to_csv(folder / "reduced_forecast_components.csv", index=False, encoding="utf-8-sig")
    comparison = {"10 HIs + SOH": old_tables["TimeBridge-MLP"]}
    if cli.extra_features and cli.reference_seven_run:
        prior = cli.reference_seven_run / dataset / optimizer
        prior_config = read_json(prior / "run_config.json")
        if (not read_json(prior / "completion.json").get("complete")
                or prior_config["removed_features"] != DROPPED
                or prior_config["retained_features"] != [n for n in ALL_FEATURES if n not in DROPPED]
                or prior_config["parameters_reused_without_search"] != parameters
                or prior_config["bounds"] != bounds or prior_config["data"]["sha256"] != provenance["sha256"]
                or prior_config["seed"] != SEED or prior_config["horizon"] != HORIZON):
            raise ValueError(f"{dataset}: seven-factor comparison experiment differs")
        seven = pd.read_csv(prior / "HI7_TimeBridge-MLP_test_predictions.csv")
        audit_predictions(seven, frame, HORIZON, bounds[-1])
        comparison["7 HIs + SOH"] = seven
        seven.to_csv(folder / "HI7_TimeBridge-MLP_test_predictions.csv", index=False, encoding="utf-8-sig")
        rows.append({"dataset": dataset, "optimizer": optimizer, "health_factors": 7,
                     "input_channels": 8, "model": "TimeBridge + MLP", "seed": SEED,
                     "points": len(seven), **module.metrics(seven.SOH_true, seven.SOH_pred)})
    comparison[f"{len(RETAINED)} HIs + SOH"] = reduced_tables["TimeBridge-MLP"]
    pd.DataFrame(rows).to_csv(folder / "metrics.csv", index=False, encoding="utf-8-sig")
    plot_predictions(dataset, comparison, folder)
    if dataset == "CS2_37":
        regional = []
        for name, table in comparison.items():
            for scope, selected in (("cycles 995-1002", table[table.cycle.between(995, 1002)]),
                                    ("cycles 1011+", table[table.cycle.ge(1011)])):
                regional.append({"dataset": dataset, "optimizer": optimizer, "inputs": name,
                                 "scope": scope, "points": len(selected),
                                 **module.metrics(selected.SOH_true, selected.SOH_pred)})
        pd.DataFrame(regional).to_csv(folder / "regional_metrics.csv", index=False, encoding="utf-8-sig")
    save_json(folder / "verification.json", {
        "archived_predictions_reproduced": True, "scaler_fit_on_training_only": True,
        "retained_scalers_equal_full_feature_scalers": True,
        "base_frozen_during_MLP_training": digest(base) == base_hash,
        "TimeBridge_input_channels": config.enc_in, "MLP_input_features": mlp.net[0].in_features,
        "removed_factors_absent_from_input_columns": not bool(set(DROPPED) & set(columns)),
    })
    save_json(folder / "progress.json", {"stage": "complete", "dataset": dataset})
    save_json(folder / "completion.json", {"complete": True, "dataset": dataset})
    LOG.info("%s %s RMSE | 10 HIs=%.6f | %d HIs=%.6f", dataset, optimizer,
             rows[1]["RMSE"], len(RETAINED), rows[3]["RMSE"])
    return rows


def main():
    global DROPPED, RETAINED
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--algorithms", nargs="+", choices=ALGORITHMS, default=["Chaotic-DBO-MLP"])
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--drop-features", nargs=3, choices=ALL_FEATURES,
                        default=["HI2", "HI6", "HI7"],
                        help="Remove these three from the ORIGINAL ten HIs, not a previous subset")
    parser.add_argument("--extra-features", nargs="*", choices=EXTRA_FEATURES, default=[])
    parser.add_argument("--extra-factor-root", type=Path,
                        default=ROOT / "artifacts/CS2_IC_peak_width_CC_voltage_kurtosis")
    parser.add_argument("--reference-seven-run", type=Path,
                        default=ROOT / "results/CS2_H8_DBO_drop_HI2_HI6_HI7/20261218_160757_130054")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--check-only", action="store_true")
    cli = parser.parse_args()
    if len(set(cli.datasets)) != len(cli.datasets) or len(set(cli.algorithms)) != len(cli.algorithms):
        parser.error("Duplicate dataset or optimizer")
    if len(set(cli.drop_features)) != 3:
        parser.error("Choose three distinct original HIs")
    if len(set(cli.extra_features)) != len(cli.extra_features):
        parser.error("Duplicate extra factors")
    DROPPED = [name for name in ALL_FEATURES if name in cli.drop_features]
    RETAINED = [name for name in ALL_FEATURES if name not in DROPPED]
    assert len(RETAINED) == 7 and len(DROPPED) == 3
    RETAINED += cli.extra_features
    if any(value is not None and value < 1 for value in (cli.epochs, cli.patience)):
        parser.error("Epochs and patience must be positive")
    if cli.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if cli.device == "auto" else cli.device)
    output_root = cli.output_root or OUTPUT_ROOT.parent / ("CS2_H8_DBO_drop_" + "_".join(DROPPED))
    if cli.extra_features and cli.output_root is None:
        output_root = output_root.with_name(output_root.name + "_plus_" + "_".join(cli.extra_features))
    output = cli.run_dir or output_root / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    settings = {
        "datasets": cli.datasets, "optimizers": cli.algorithms, "removed_features": DROPPED,
        "retained_features": RETAINED, "observed_SOH_included": True,
        "added_features": cli.extra_features, "extra_factor_root": str(cli.extra_factor_root),
        "reference_seven_run": str(cli.reference_seven_run) if cli.extra_features else None,
        "feature_selection_start": "Original ten health indicators",
        "history": HISTORY, "horizon": HORIZON, "seed": SEED, "device": str(device),
        "source_batch": str(SOURCE), "split": [.5, .1, .1, .1, .2],
        "new_hyperparameter_search": False, "new_TimeBridge_training": True,
        "new_MLP_training": True, "MLP_loss": "MSE", "MLP_checkpoint_min_epoch": 1,
        "epochs_override": cli.epochs, "patience_override": cli.patience,
        "torch_threads": torch.get_num_threads(), "torch_version": str(torch.__version__),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    if not cli.check_only:
        output.mkdir(parents=True, exist_ok=cli.run_dir is not None)
        settings_path = output / "experiment_settings.json"
        if settings_path.exists() and read_json(settings_path) != settings:
            raise ValueError("Saved experiment settings differ")
        save_json(settings_path, settings)
        logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", handlers=[
            logging.StreamHandler(), logging.FileHandler(output / "run.log", encoding="utf-8")])
        LOG.info("Output: %s | device=%s | torch_threads=%d", output, device, torch.get_num_threads())
    rows = []
    for dataset in cli.datasets:
        for optimizer in cli.algorithms:
            rows.extend(run_one(dataset, optimizer, cli, device, output))
            if rows:
                pd.DataFrame(rows).to_csv(output / "all_dataset_metrics.csv", index=False, encoding="utf-8-sig")
                plot_metrics(rows, output)
    if not cli.check_only:
        save_json(output / "completion.json", {"complete": True, "datasets": cli.datasets,
                                             "optimizers": cli.algorithms})
        print(pd.DataFrame(rows).to_string(index=False))
        print(f"Results: {output}")


if __name__ == "__main__":
    main()
