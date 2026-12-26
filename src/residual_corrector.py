"""Append causally available TimeBridge errors to the residual MLP.

Default source: nine-HI H8 experiment (seven original HIs + IC peak width and
CC voltage kurtosis). Each battery keeps its own frozen TimeBridge/scaler and
hyperparameters. Fit/select/test use 60-70/70-80/80-100%, respectively. A dense
cache serves earlier nonoverlapping H8 blocks; current/future errors cannot
enter a sample. Left padding is zero; an observed-fraction input marks padding.
--residual-count chooses 4, 6, 8, 16, 32 or 64 errors (default: 64).
For counts below eight, take the most recent entries of the previous H8 block.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from data_protocol import (
    DATASETS, REFERENCE, ROOT, input_for, read_json, save_json, source_for,
)
from base_training import corrector_learning_rate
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


SOURCE = ROOT / "results/CS2_H8_DBO_drop_HI2_HI6_HI7_plus_HI11_HI12/20261218_164620_729506"
OUTPUT = ROOT / "results/CS2_H8_nine_HIs_MLP_past64_residuals"
HISTORY, HORIZON, MEMORY, SEED = 64, 8, 64, 2004
OPTIMIZER = "Chaotic-DBO-MLP"
MODEL_NAMES = ("Ordinary MLP", "MLP + past 64 residuals")
LOG = logging.getLogger("past64_residuals")


def blocks_from_model(base, values, first_origin, device):
    origins = np.arange(first_origin, len(values) - HORIZON + 1, dtype=int)
    prediction = forecast_origins(base, values, origins, HISTORY, device)
    target_rows = origins[:, None] + np.arange(HORIZON)
    return values[target_rows, -1] - prediction


class ObservedResidualContext:
    def __init__(self, blocks, first_origin):
        self.blocks, self.first_origin = blocks, first_origin

    def get(self, origins):
        origins = np.asarray(origins, dtype=int)
        block_count = (MEMORY + HORIZON - 1) // HORIZON
        issued = origins[:, None] - HORIZON * np.arange(block_count, 0, -1)
        assert (issued + HORIZON - 1 < origins[:, None]).all()
        indices = issued - self.first_origin
        valid = indices >= 0
        if valid.any() and (indices[valid] >= len(self.blocks)).any():
            raise ValueError("Requested an error block outside the observed cache")
        residuals = np.zeros((*issued.shape, HORIZON), dtype=np.float32)
        residuals[valid] = self.blocks[indices[valid]]
        count = np.minimum(valid.sum(axis=1).astype(int) * HORIZON, MEMORY)
        return residuals.reshape(len(origins), block_count * HORIZON)[:, -MEMORY:], count

    def __call__(self, windows, origins):
        residuals, count = self.get(origins)
        residual_channel = np.zeros((*windows.shape[:2], 1), dtype=np.float32)
        residual_channel[:, -MEMORY:, 0] = residuals
        flag = np.broadcast_to((count / MEMORY).astype(np.float32)[:, None, None],
                               (len(windows), HISTORY, 1))
        return np.concatenate((windows, residual_channel, flag), axis=2).astype(np.float32)

    def audit(self, origins, frame):
        origins = np.asarray(origins, dtype=int)
        residuals, count = self.get(origins)
        table = pd.DataFrame(residuals, columns=[f"error_t_minus_{lag}" for lag in range(MEMORY, 0, -1)])
        table.insert(0, "forecast_origin_row", origins)
        table.insert(1, "last_observed_cycle", frame.cycle.to_numpy()[origins - 1])
        table.insert(2, "valid_residual_count", count)
        table.insert(3, "first_residual_target_row", np.where(count > 0, origins - count, np.nan))
        table.insert(4, "last_residual_target_row", np.where(count > 0, origins - 1, np.nan))
        valid = table.valid_residual_count.gt(0)
        assert (table.loc[valid, "first_residual_target_row"] >= self.first_origin).all()
        assert (table.loc[valid, "last_residual_target_row"] < table.loc[valid, "forecast_origin_row"]).all()
        return table


class PastResidualMLP(ResidualMLP):
    def __init__(self, channels, hidden, dropout):
        super().__init__(HISTORY, channels, HORIZON, hidden=hidden, dropout=dropout,
                         extra_inputs=MEMORY + 1)

    def input_features(self, x, base):
        if x.shape[-1] != self.channels + 2:
            raise ValueError("Expected historical variables, residuals and a valid-length flag")
        features = super().input_features(x[..., :self.channels], base)
        return torch.cat((features, x[:, -MEMORY:, self.channels],
                          x[:, -1, self.channels + 1:]), dim=1)


def make_model(channels, args, use_residuals, device):
    seed_all(SEED)
    plain = ResidualMLP(HISTORY, channels, HORIZON, hidden=args.mlp_hidden, dropout=args.mlp_dropout)
    if not use_residuals:
        return plain.to(device)
    rng = torch.get_rng_state()
    model = PastResidualMLP(channels, args.mlp_hidden, args.mlp_dropout)
    with torch.no_grad():
        shared = plain.net[0].in_features
        model.net[0].weight[:, :shared].copy_(plain.net[0].weight)
        model.net[0].weight[:, shared:].zero_()
        model.net[0].bias.copy_(plain.net[0].bias)
        model.net[-1].load_state_dict(plain.net[-1].state_dict())
    torch.set_rng_state(rng)
    return model.to(device)


def fit_corrector(model, fit_inputs, bfit, fit_targets, val_inputs, bval, val_targets,
                  val_mask, args, device, epochs, patience):
    # Both model variants see exactly the same fit origins, targets and order.
    loader = DataLoader(TensorDataset(torch.from_numpy(fit_inputs), torch.from_numpy(bfit),
                                      torch.from_numpy(fit_targets - bfit)),
                        batch_size=args.batch_size, shuffle=True, num_workers=0,
                        generator=torch.Generator().manual_seed(SEED))
    vx, vb, vy, mask = (torch.from_numpy(a).to(device)
                        for a in (val_inputs, bval, val_targets, val_mask))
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
                raise FloatingPointError("Nonfinite residual learning loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            total += float(loss.item()) * len(windows)
        val = validate()
        history.append({"epoch": epoch, "eligible": True,
                        "train_residual_mse": total / len(fit_inputs), "validation_mse_scaled": val})
        if np.isfinite(val) and val < best:
            best, best_epoch, stale = val, epoch, 0
            state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
        if epoch == 1 or epoch % 10 == 0 or stale >= patience:
            LOG.info("MLP epoch=%d best_epoch=%s validation_MSE=%.8f", epoch, best_epoch, val)
        if stale >= patience:
            break
    if state is None:
        raise FloatingPointError("No trained MLP checkpoint")
    model.load_state_dict(state)
    return model.eval(), best_epoch, float(best), history


def check_context_causality(blocks, first_origin, origin):
    context = ObservedResidualContext(blocks, first_origin)
    target_rows = first_origin + np.arange(len(blocks))[:, None] + np.arange(HORIZON)
    altered = blocks.copy()
    altered[target_rows >= origin] += 1000.
    other = ObservedResidualContext(altered, first_origin)
    a, n = context.get([origin])
    b, m = other.get([origin])
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(n, m)


def check_synthetic_context():
    start = 100
    errors = np.arange(120, dtype=np.float32)[:, None] + np.arange(HORIZON, dtype=np.float32)[None] / 10
    context = ObservedResidualContext(errors, start)
    _, count = context.get([100, 107, 108, 115, 116, 164])
    np.testing.assert_array_equal(count, np.minimum([0, 0, 8, 8, 16, 64], MEMORY))
    values, _ = context.get([108])
    take = min(MEMORY, HORIZON)
    np.testing.assert_array_equal(values[0, -take:], errors[0, -take:])
    np.testing.assert_array_equal(values[0, :-take], 0.)
    late_values, _ = context.get([start + 64])
    block_count = (MEMORY + HORIZON - 1) // HORIZON
    prior_origins = start + 64 - HORIZON * np.arange(block_count, 0, -1)
    expected = errors[prior_origins - start].reshape(-1)[-MEMORY:]
    np.testing.assert_array_equal(late_values[0], expected)
    check_context_causality(errors, start, 164)


def load_data(dataset, source_batch, device):
    source = source_batch / dataset / OPTIMIZER
    if not read_json(source / "completion.json").get("complete"):
        raise ValueError(f"{dataset}: source run incomplete")
    config = read_json(source / "run_config.json")
    if (config["dataset"] != dataset or config["seed"] != SEED or config["history"] != HISTORY
            or config["horizon"] != HORIZON or config["split"] != [.5, .1, .1, .1, .2]):
        raise ValueError("Unexpected source experiment")
    _, _, original_config, _ = source_for(dataset)
    original_path, provenance = input_for(dataset, original_config)
    if config["data"]["sha256"] != provenance["sha256"]:
        raise ValueError("Source health factors changed")
    frame = pd.read_csv(original_path)
    frame = frame.loc[~frame.cycle.isin(provenance["excluded_cycles"])].reset_index(drop=True)
    additions = config.get("added_features", [])
    if additions:
        extra_root = ROOT / "artifacts/CS2_IC_peak_width_CC_voltage_kurtosis" / dataset
        extra_path = extra_root / "health_factors.csv"
        extra_metadata = read_json(extra_root / "peak_feature_metadata.json")
        if hashlib.sha256(extra_path.read_bytes()).hexdigest() != extra_metadata["output_sha256"]:
            raise ValueError("New health factors changed")
        if config["extra_feature_provenance"]["output_sha256"] != extra_metadata["output_sha256"]:
            raise ValueError("Extra-factor data differ from the source model")
        extra = pd.read_csv(extra_path)
        np.testing.assert_array_equal(extra.cycle, frame.cycle)
        frame[additions] = extra[additions].to_numpy()
    features = config["retained_features"]
    frame = frame[["cycle", *features, "SOH"]].copy()
    module = load(f"past64_base_{dataset}", REFERENCE / "timebridge_backbone.py")
    module.FEATURES = features.copy()
    processor = module.TrainOnlyPreprocessor()
    bounds = config["bounds"]
    values = processor.fit_transform(frame.iloc[:bounds[-1]], bounds[0])
    checkpoint = torch.load(source / "best_model.pt", map_location="cpu", weights_only=True)
    for key in ("mean", "std", "fill"):
        np.testing.assert_allclose(processor.state()[key], checkpoint["preprocessing"][key], rtol=1e-10, atol=1e-12)
    if checkpoint["model_config"]["enc_in"] != values.shape[-1]:
        raise ValueError("Source input channels differ")
    base = module.build_plain_timebridge(SimpleNamespace(**checkpoint["model_config"]))
    base.load_state_dict(checkpoint["model_state_dict"])
    base.to(device).requires_grad_(False).eval()
    return source, config, frame, module, processor, values, base


def plot_predictions(dataset, predictions, output):
    fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    ax.plot(predictions.cycle, predictions.SOH_true, color="#202428", lw=1.6, label="Measured SOH")
    for column, name, color in (("ordinary_mlp", MODEL_NAMES[0], "#2878b5"),
                                (f"past{MEMORY}_mlp", MODEL_NAMES[1], "#c54e56")):
        ax.plot(predictions.cycle, predictions[column], color=color, lw=1.2, label=name)
    ax.set(title=dataset, xlabel="Cycle", ylabel="SOH")
    ax.grid(alpha=.2)
    ax.legend(frameon=False)
    fig.savefig(output / "prediction_comparison.png", dpi=300)
    plt.close(fig)


def plot_metrics(rows, output):
    frame = pd.DataFrame(rows)
    datasets = frame.dataset.drop_duplicates().tolist()
    x, width = np.arange(len(datasets)), .34
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), layout="constrained")
    for ax, metric in zip(axes.flat, ("RMSE", "MAE", "MAPE", "R2")):
        for index, (model, color) in enumerate(zip(MODEL_NAMES, ("#2878b5", "#c54e56"))):
            group = frame.loc[frame.model.eq(model)].set_index("dataset")
            bars = ax.bar(x + (index - .5) * width, group.loc[datasets, metric], width,
                          color=color, label=model)
            ax.bar_label(bars, fmt="%.4f", fontsize=8, padding=3)
        ax.set(title=metric, xticks=x, xticklabels=datasets)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
        ax.margins(y=.15)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="outside upper center", ncol=2, frameon=False)
    fig.savefig(output / "performance_comparison.png", dpi=300)
    plt.close(fig)


def run_one(dataset, cli, device, output):
    source, config, frame, module, processor, values, base = load_data(dataset, cli.source_batch, device)
    bounds = config["bounds"]
    fit_frame = frame.iloc[:bounds[-1]]
    first_origin = bounds[1]  # The fixed base is available only after base selection.
    blocks = blocks_from_model(base, values, first_origin, device)
    context = ObservedResidualContext(blocks, first_origin)
    check_context_causality(blocks, first_origin, bounds[2])
    train_origins = np.arange(bounds[1], bounds[2] - HORIZON + 1, dtype=int)
    val_origins = np.arange(bounds[2], bounds[3], HORIZON, dtype=int)
    bfit = forecast_origins(base, values, train_origins, HISTORY, device)
    bval = forecast_origins(base, values, val_origins, HISTORY, device)
    x, y, _, fit_audit = build_samples(values, train_origins, HISTORY, HORIZON, bfit, bounds[2])
    vx, vy, mask, val_audit = build_samples(values, val_origins, HISTORY, HORIZON, bval, bounds[3])
    assert fit_audit.target_row.max() < bounds[2] <= val_audit.target_row.min()
    assert val_audit.target_row.max() < bounds[3]
    params = config["parameters_reused_without_search"]
    args = SimpleNamespace(**{**read_json(REFERENCE / "run_config.json")["arguments"],
                              **params, "seed": SEED, "horizon": HORIZON})
    if cli.check_only:
        model = make_model(values.shape[-1], args, True, device).eval()
        appended = context(x[:2], train_origins[:2])
        with torch.inference_mode():
            correction = model(torch.from_numpy(appended).to(device), torch.from_numpy(bfit[:2]).to(device))
        assert correction.shape == (2, HORIZON) and torch.isfinite(correction).all()
        start_context = context.audit(train_origins, fit_frame)
        assert len(start_context) == len(train_origins)
        LOG.info("%s checked: %d -> %d MLP inputs; %d fit samples retained",
                 dataset, model.net[0].in_features - MEMORY - 1, model.net[0].in_features, len(train_origins))
        print(f"{dataset}: {model.net[0].in_features - MEMORY - 1} -> {model.net[0].in_features} inputs; "
              f"fit samples={len(train_origins)}; causal/warmup checks passed", flush=True)
        return []

    folder = output / dataset
    folder.mkdir(parents=True)
    base_hash, scaler = digest(base), processor.state()
    context.audit(train_origins, fit_frame).to_csv(folder / "training_residual_inputs.csv", index=False)
    context.audit(val_origins, fit_frame).to_csv(folder / "validation_residual_inputs.csv", index=False)
    fit_audit.to_csv(folder / "residual_training_targets.csv", index=False)
    epochs, patience = cli.epochs or config["epochs"], cli.patience or config["patience"]
    save_json(folder / "run_config.json", {
        "dataset": dataset, "source_run": str(source), "source_data": config["data"],
        "input_columns": config["input_columns"], "parameters": params, "scaler": scaler,
        "history": HISTORY, "horizon": HORIZON, "seed": SEED, "bounds": bounds,
        "split": config["split"], "max_residual_inputs": MEMORY, "valid_length_input": True,
        "earliest_residual_origin_row": first_origin, "residual_definition": "Observed SOH - frozen TimeBridge",
        "residual_units": "SOH divided by base-training SOH std, no extra centering",
        "warmup": f"Left zero padding; append valid_count/{MEMORY}; preserve every MLP fit sample",
        "residual_block_lags": list(range(((MEMORY + HORIZON - 1) // HORIZON) * HORIZON,
                                           0, -HORIZON)),
        "residual_block_selection": f"Keep the latest {MEMORY} targets of preceding completed H8 blocks",
        "residual_targets": "Each selected H8 block is fully observed before current origin",
        "fit_samples": len(train_origins), "epochs": epochs, "patience": patience,
        "frozen_base_sha256": base_hash, "checkpoint_selection_min_epoch": 1,
    })
    trained = {}
    residual_key = f"past{MEMORY}_mlp"
    for name, augmented in (("ordinary_mlp", False), (residual_key, True)):
        LOG.info("%s training %s", dataset, name)
        model = make_model(values.shape[-1], args, augmented, device)
        train_x = context(x, train_origins) if augmented else x
        val_x = context(vx, val_origins) if augmented else vx
        model, epoch, mse, history = fit_corrector(
            model, train_x, bfit, y, val_x, bval, vy, mask, args, device, epochs, patience)
        trained[name] = model
        pd.DataFrame(history).to_csv(folder / f"{name}_training.csv", index=False)
        torch.save({"model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "parameters": params, "channels": values.shape[-1], "horizon": HORIZON,
                    "history": HISTORY, "input_features": model.net[0].in_features, "best_epoch": epoch,
                    "validation_RMSE": float(np.sqrt(mse) * processor.std[-1]),
                    "residual_count": MEMORY if augmented else 0,
                    "frozen_base_sha256": base_hash}, folder / f"{name}.pt")
    assert digest(base) == base_hash

    # Held-out values are prepared only after both MLP checkpoints are selected.
    full_values = processor.fit_transform(frame, bounds[0])
    assert processor.state() == scaler
    np.testing.assert_array_equal(full_values[:bounds[-1]], values)
    full_blocks = blocks_from_model(base, full_values, first_origin, device)
    np.testing.assert_allclose(full_blocks[:len(blocks)], blocks, rtol=0, atol=1e-6)
    test_context = ObservedResidualContext(full_blocks, first_origin)
    check_context_causality(full_blocks, first_origin, bounds[-1])
    test_origins = np.arange(bounds[-1], len(frame), HORIZON, dtype=int)
    test_context.audit(test_origins, frame).to_csv(folder / "test_residual_inputs.csv", index=False)
    rows, joined = [], None
    tables = {}
    for (name, model), label in zip(trained.items(), MODEL_NAMES):
        output_tables, components = evaluate(
            base, model, full_values, frame, HORIZON, bounds[-1], processor, device,
            input_transform=test_context if name == residual_key else None)
        table = output_tables["TimeBridge-MLP"]
        audit_predictions(table, frame, HORIZON, bounds[-1])
        table.to_csv(folder / f"{name}_test_predictions.csv", index=False, encoding="utf-8-sig")
        components.to_csv(folder / f"{name}_components.csv", index=False)
        if joined is None:
            joined = table.drop(columns="SOH_pred").copy()
        joined[name] = table.SOH_pred
        tables[name] = table
        rows.append({"dataset": dataset, "model": label, "seed": SEED, "points": len(table),
                     "history": HISTORY, "horizon": HORIZON,
                     "input_features": model.net[0].in_features,
                     **module.metrics(table.SOH_true, table.SOH_pred)})
    saved = pd.read_csv(source / f"HI{len(config['retained_features'])}_TimeBridge-MLP_test_predictions.csv")
    np.testing.assert_array_equal(saved.cycle, joined.cycle)
    np.testing.assert_allclose(joined.ordinary_mlp, saved.SOH_pred, rtol=0, atol=1e-6)
    joined.to_csv(folder / "test_predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(rows).to_csv(folder / "metrics.csv", index=False, encoding="utf-8-sig")
    if dataset == "CS2_37":
        regional = []
        for name, table in tables.items():
            for scope, group in (("cycles 995-1002", table[table.cycle.between(995, 1002)]),
                                 ("cycles 1011+", table[table.cycle.ge(1011)])):
                regional.append({"dataset": dataset, "model": name, "scope": scope, "points": len(group),
                                 **module.metrics(group.SOH_true, group.SOH_pred)})
        pd.DataFrame(regional).to_csv(folder / "regional_metrics.csv", index=False)
    plot_predictions(dataset, joined, folder)
    save_json(folder / "verification.json", {
        "ordinary_MLP_reproduces_archived_test_predictions": True,
        "frozen_TimeBridge_unchanged": digest(base) == base_hash,
        "future_errors_mutated_without_changing_current_context": True,
        "all_fit_origins_retained": True,
        "fit_cache_excludes_heldout_test": True,
    })
    save_json(folder / "completion.json", {"complete": True, "dataset": dataset})
    LOG.info("%s RMSE | ordinary=%.6f | past%d=%.6f",
             dataset, rows[0]["RMSE"], MEMORY, rows[1]["RMSE"])
    return rows


def main():
    global MEMORY, MODEL_NAMES
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--source-batch", type=Path, default=SOURCE)
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--residual-count", type=int, choices=(4, 6, 8, 16, 32, 64), default=64)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--check-only", action="store_true")
    cli = parser.parse_args()
    if len(set(cli.datasets)) != len(cli.datasets):
        parser.error("Duplicate dataset")
    if any(v is not None and v < 1 for v in (cli.epochs, cli.patience)):
        parser.error("Epochs and patience must be positive")
    if cli.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    MEMORY = cli.residual_count
    MODEL_NAMES = ("Ordinary MLP", f"MLP + past {MEMORY} residuals")
    check_synthetic_context()
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if cli.device == "auto" else cli.device)
    output = cli.output_root / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if not cli.check_only:
        output.mkdir(parents=True)
        logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", handlers=[
            logging.StreamHandler(), logging.FileHandler(output / "run.log", encoding="utf-8")])
        save_json(output / "experiment_settings.json", {
            "datasets": cli.datasets, "source_batch": str(cli.source_batch),
            "history": HISTORY, "horizon": HORIZON, "residual_count": MEMORY, "seed": SEED,
            "device": str(device), "torch_threads": torch.get_num_threads(),
            "TimeBridge_retrained": False, "MLP_variants_retrained": list(MODEL_NAMES),
            "history_error_warmup": "Zero padding plus observed fraction",
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        })
        LOG.info("Output: %s | device=%s | torch_threads=%d", output, device, torch.get_num_threads())
    rows = []
    for dataset in cli.datasets:
        rows.extend(run_one(dataset, cli, device, output))
        if rows:
            pd.DataFrame(rows).to_csv(output / "all_dataset_metrics.csv", index=False, encoding="utf-8-sig")
            plot_metrics(rows, output)
    if not cli.check_only:
        save_json(output / "completion.json", {"complete": True, "datasets": cli.datasets})
        print(pd.DataFrame(rows).to_string(index=False))
        print(f"Results: {output}")


if __name__ == "__main__":
    main()
