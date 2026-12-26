"""Four-arm ablation: seven-HI TimeBridge + integrated historical-error MLP.

A: fixed reference TimeBridge. B: same base + residual MLP with eight past
errors. C/D: the same full model independently tuned by standard/logistic-
initialized DBO. Same 13D space, exact population*iterations call budget,
seed 2004, L64/H8 and chronological 50/10/10/10/20. No cross-battery fitting.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import os
import shutil
from datetime import datetime
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import residual_corrector as residual
from timebridge_adapter import configure_module
from data_protocol import (
    DATASETS, REFERENCE, ROOT, input_for, read_json, save_json, source_for,
)
from base_training import (
    PAPER_WEATHER, chaotic_population, decode_parameters, fit_base, make_search_space,
)
from residual_training import build_samples, digest, evaluate, forecast_origins, load, seed_all
from wavelet_residual import audit_predictions
from dung_beetle_optimizer import dung_beetle_optimize

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch


HISTORY, HORIZON, SEED = 64, 8, 2004
FEATURES = ["HI1", "HI3", "HI4", "HI5", "HI8", "HI9", "HI10"]
OUTPUT_ROOT = ROOT / "results/CS2_seven_HIs_past8_DBO_ablation"
LOG = logging.getLogger("past8_dbo_ablation")
ARMS = {
    "A": {"name": "Fixed-TimeBridge", "label": "TimeBridge", "optimizer": "fixed",
          "residual_module": False, "color": "#92999f"},
    "B": {"name": "Fixed-TimeBridge-ResidualMLP", "label": "TimeBridge + Residual MLP",
          "optimizer": "fixed", "residual_module": True, "color": "#d19737"},
    "C": {"name": "Standard-DBO-ResidualMLP", "label": "DBO + Residual MLP",
          "optimizer": "standard", "residual_module": True, "color": "#2878b5"},
    "D": {"name": "Chaotic-DBO-ResidualMLP", "label": "Chaotic DBO + Residual MLP",
          "optimizer": "chaotic", "residual_module": True, "color": "#248e75"},
}
METRICS = ("RMSE", "MAE", "MAPE", "R2")


def atomic_json(path, value):
    temporary = path.with_suffix(".tmp")
    save_json(temporary, value)
    temporary.replace(path)


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(dataset):
    _, _, reference, _ = source_for(dataset)
    path, provenance = input_for(dataset, reference)
    frame = pd.read_csv(path)
    frame = frame.loc[~frame.cycle.isin(provenance["excluded_cycles"])].reset_index(drop=True)
    frame = frame[["cycle", *FEATURES, "SOH"]].copy()
    assert frame.cycle.is_monotonic_increasing and frame.cycle.is_unique
    module = load(f"seven_hi_past8_dbo_{dataset}",
                  REFERENCE / "timebridge_backbone.py")
    module.FEATURES = FEATURES.copy()
    bounds = provenance["bounds"]
    processor = module.TrainOnlyPreprocessor()
    fit_frame = frame.iloc[:bounds[-1]]
    values = processor.fit_transform(fit_frame, bounds[0])
    assert values.shape == (bounds[-1], 8) and np.isfinite(values).all()
    return SimpleNamespace(dataset=dataset, frame=frame, fit_frame=fit_frame, values=values,
                           bounds=bounds, processor=processor, module=module,
                           adapter=configure_module(module, 8), data=provenance)


def fit_pipeline(prepared, params, training, cli, device, *, final=False):
    args = SimpleNamespace(**{**training, **params, "seq_len": HISTORY, "horizon": HORIZON,
                              "seed": SEED, "device": str(device)})
    epochs = cli.final_epochs if final else cli.search_epochs
    patience = cli.final_patience if final else cli.search_patience
    base, config, base_epoch, base_loss, base_history = fit_base(
        prepared.adapter, prepared.values, args, prepared.bounds, device, epochs, patience)
    base.requires_grad_(False).eval()
    if final:
        LOG.info("%s final TimeBridge trained=%d best_epoch=%d", prepared.dataset, len(base_history), base_epoch)
    first = prepared.bounds[1]
    dense_origins = np.arange(first, len(prepared.values) - HORIZON + 1, dtype=int)
    dense_forecast = forecast_origins(base, prepared.values, dense_origins, HISTORY, device)
    targets = dense_origins[:, None] + np.arange(HORIZON)
    blocks = prepared.values[targets, -1] - dense_forecast
    context = residual.ObservedResidualContext(blocks, first)
    residual.check_context_causality(blocks, first, prepared.bounds[2])
    fit_origins = np.arange(first, prepared.bounds[2] - HORIZON + 1, dtype=int)
    val_origins = np.arange(prepared.bounds[2], prepared.bounds[3], HORIZON, dtype=int)
    bfit = dense_forecast[fit_origins - first]
    bval = forecast_origins(base, prepared.values, val_origins, HISTORY, device)
    x, y, _, fit_audit = build_samples(prepared.values, fit_origins, HISTORY, HORIZON,
                                      bfit, prepared.bounds[2])
    vx, vy, mask, val_audit = build_samples(prepared.values, val_origins, HISTORY, HORIZON,
                                           bval, prepared.bounds[3])
    assert fit_audit.target_row.max() < prepared.bounds[2] <= val_audit.target_row.min()
    assert val_audit.target_row.max() < prepared.bounds[3]
    base_hash = digest(base) if final else None
    corrector = residual.make_model(8, args, True, device)
    corrector, mlp_epoch, mlp_loss, mlp_history = residual.fit_corrector(
        corrector, context(x, fit_origins), bfit, y, context(vx, val_origins), bval, vy, mask,
        args, device, epochs, patience)
    assert mlp_epoch >= 1 and corrector.net[0].in_features == 97
    if final:
        assert digest(base) == base_hash
    return {"base": base, "corrector": corrector, "config": config,
            "parameters": params, "base_epoch": base_epoch, "base_loss": base_loss,
            "mlp_epoch": mlp_epoch, "mlp_loss": mlp_loss,
            "base_history": base_history, "mlp_history": mlp_history,
            "fitness": float(np.sqrt(mlp_loss) * prepared.processor.std[-1]),
            "context": context, "base_hash": base_hash, "fit_origins": fit_origins,
            "val_origins": val_origins, "fit_audit": fit_audit}


def save_final(folder, fitted, prepared, arm):
    folder.mkdir(parents=True, exist_ok=True)
    params = fitted["parameters"]
    torch.save({"model_state_dict": {k: v.detach().cpu() for k, v in fitted["base"].state_dict().items()},
                "model_config": vars(fitted["config"]), "parameters": params,
                "preprocessing": prepared.processor.state(), "bounds": prepared.bounds,
                "best_epoch": fitted["base_epoch"], "input_columns": [*FEATURES, "SOH"]},
               folder / "best_model.pt")
    if ARMS[arm]["residual_module"]:
        torch.save({"model_state_dict": {k: v.detach().cpu() for k, v in fitted["corrector"].state_dict().items()},
                    "parameters": params, "best_epoch": fitted["mlp_epoch"], "channels": 8,
                    "history": HISTORY, "horizon": HORIZON, "residual_count": 8,
                    "input_features": 97, "frozen_base_sha256": fitted["base_hash"]},
                   folder / "best_corrector.pt")
        pd.DataFrame(fitted["mlp_history"]).to_csv(folder / "mlp_training_history.csv", index=False)
        fitted["fit_audit"].to_csv(folder / "residual_training_targets.csv", index=False)
        fitted["context"].audit(fitted["fit_origins"], prepared.fit_frame).to_csv(
            folder / "training_error_inputs.csv", index=False)
        fitted["context"].audit(fitted["val_origins"], prepared.fit_frame).to_csv(
            folder / "validation_error_inputs.csv", index=False)
    pd.DataFrame(fitted["base_history"]).to_csv(folder / "base_training_history.csv", index=False)
    save_json(folder / "final_validation.json", {
        "base_best_epoch": fitted["base_epoch"], "MLP_best_epoch": fitted["mlp_epoch"]
        if ARMS[arm]["residual_module"] else None,
        "base_selection_RMSE": float(np.sqrt(fitted["base_loss"]) * prepared.processor.std[-1]),
        "full_model_selection_RMSE": fitted["fitness"] if ARMS[arm]["residual_module"] else None,
    })
    save_json(folder / "run_config.json", {
        "dataset": prepared.dataset, "arm": arm, **ARMS[arm], "parameters": params,
        "input_columns": [*FEATURES, "SOH"], "data": prepared.data, "bounds": prepared.bounds,
        "split": [.5, .1, .1, .1, .2], "history": HISTORY, "horizon": HORIZON, "seed": SEED,
        "residual_module_definition": "MLP with eight observed TimeBridge errors and valid-length flag",
        "preprocessing": prepared.processor.state(), "frozen_base_sha256": fitted["base_hash"],
    })
    save_json(folder / "fit_complete.json", {"complete": True})


def search(prepared, space, training, cli, device, folder, algorithm, cache):
    folder.mkdir(parents=True, exist_ok=True)
    selected = folder / "best_parameters.json"
    if selected.exists() and (folder / "search_complete.json").exists():
        return read_json(selected)["parameters"]
    cache_path = folder.parent / "candidate_cache.json"
    population = (np.random.default_rng(SEED).random((cli.population, len(space)))
                  if algorithm == "standard" else chaotic_population(SEED, cli.population, len(space)))
    save_json(folder / "initial_population.json", {
        "algorithm": algorithm, "parameters_order": list(space), "seed": SEED,
        "first_candidate_injected": False, "positions": population.tolist(),
        "parameters": [decode_parameters(p, space) for p in population],
    })
    records, global_best = [], None

    def objective(position):
        nonlocal global_best
        params = decode_parameters(position, space)
        key = json.dumps(params, sort_keys=True)
        cached = key in cache
        step = len(records) + 1
        LOG.info("%s %s %d/%d START | cached=%s", prepared.dataset, algorithm,
                 step, cli.population * cli.iterations, cached)
        if not cached:
            fitted = None
            begin = perf_counter()
            try:
                fitted = fit_pipeline(prepared, params, training, cli, device)
                if not np.isfinite(fitted["fitness"]):
                    raise FloatingPointError("Nonfinite fitness")
                result = {"fitness": fitted["fitness"], "base_epoch": fitted["base_epoch"],
                          "mlp_epoch": fitted["mlp_epoch"], "error": None}
            except (FloatingPointError, torch.cuda.OutOfMemoryError) as exc:
                result = {"fitness": None, "base_epoch": None, "mlp_epoch": None, "error": str(exc)}
                LOG.warning("%s %s candidate failed: %s", prepared.dataset, algorithm, exc)
            finally:
                del fitted
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            cache[key] = {**result, "fit_seconds": perf_counter() - begin}
            atomic_json(cache_path, cache)
        result = cache[key]
        value = result["fitness"]
        if value is not None and (global_best is None or value < global_best):
            global_best = value
            atomic_json(folder / "best_so_far.json", {"parameters": params, "validation_rmse": value})
        records.append({"evaluation": step, "generation": (step - 1) // cli.population + 1,
                        "individual": (step - 1) % cli.population + 1, "cached": cached,
                        **params, **result, "best_validation_rmse": global_best})
        pd.DataFrame(records).to_csv(folder / "search_history.csv", index=False, encoding="utf-8-sig")
        atomic_json(folder.parent / "progress.json", {
            "dataset": prepared.dataset, "stage": "search", "algorithm": algorithm,
            "evaluation": step, "budget": cli.population * cli.iterations,
            "best_validation_rmse": global_best, "last_candidate_seconds": result["fit_seconds"],
            "updated": datetime.now().isoformat(),
        })
        LOG.info("%s %s %d/%d DONE | RMSE=%s | best=%s | %.1fs", prepared.dataset, algorithm,
                 step, cli.population * cli.iterations, value, global_best, result["fit_seconds"])
        return value if value is not None else np.inf

    best_position, best_fitness = dung_beetle_optimize(
        objective, len(space), population=cli.population, iterations=cli.iterations, seed=SEED,
        initial_positions=population, initial_position=None, early_stop_patience=None,
        adaptive_stagnation_patience=None, preserve_elite=False)
    assert len(records) == cli.population * cli.iterations
    params = decode_parameters(best_position, space)
    save_json(selected, {"parameters": params, "validation_rmse": float(best_fitness),
              "objective_calls": len(records), "distinct_parameters": len({json.dumps(
                  {k: row[k] for k in params}, sort_keys=True) for row in records}),
              "cached_calls": sum(row["cached"] for row in records)})
    save_json(folder / "search_complete.json", {"complete": True})
    return params


def evaluate_arm(prepared, folder, arm, device):
    checkpoint = torch.load(folder / "best_model.pt", map_location="cpu", weights_only=True)
    base = prepared.module.build_plain_timebridge(SimpleNamespace(**checkpoint["model_config"]))
    base.load_state_dict(checkpoint["model_state_dict"])
    base.to(device).eval().requires_grad_(False)
    full_values = prepared.processor.fit_transform(prepared.frame, prepared.bounds[0])
    np.testing.assert_array_equal(full_values[:prepared.bounds[-1]], prepared.values)
    assert prepared.processor.state() == checkpoint["preprocessing"]
    args = SimpleNamespace(**checkpoint["parameters"])
    corrector = residual.make_model(8, args, ARMS[arm]["residual_module"], device).eval()
    transform = None
    if ARMS[arm]["residual_module"]:
        corrector_checkpoint = torch.load(folder / "best_corrector.pt", map_location="cpu", weights_only=True)
        corrector.load_state_dict(corrector_checkpoint["model_state_dict"])
        assert digest(base) == corrector_checkpoint["frozen_base_sha256"]
        blocks = residual.blocks_from_model(base, full_values, prepared.bounds[1], device)
        transform = residual.ObservedResidualContext(blocks, prepared.bounds[1])
        residual.check_context_causality(blocks, prepared.bounds[1], prepared.bounds[-1])
        transform.audit(np.arange(prepared.bounds[-1], len(full_values), HORIZON),
                        prepared.frame).to_csv(folder / "test_error_inputs.csv", index=False)
    tables, components = evaluate(base, corrector, full_values, prepared.frame, HORIZON,
                                   prepared.bounds[-1], prepared.processor, device,
                                   input_transform=transform)
    table = tables["TimeBridge-MLP" if ARMS[arm]["residual_module"] else "TimeBridge"]
    audit_predictions(table, prepared.frame, HORIZON, prepared.bounds[-1])
    table.to_csv(folder / "test_predictions.csv", index=False, encoding="utf-8-sig")
    if ARMS[arm]["residual_module"]:
        components.to_csv(folder / "forecast_components.csv", index=False)
    row = {"dataset": prepared.dataset, "arm": arm, "model": ARMS[arm]["name"],
           "seed": SEED, "test_points": len(table), **prepared.module.metrics(table.SOH_true, table.SOH_pred)}
    save_json(folder / "metrics.json", row)
    if prepared.dataset == "CS2_37":
        regional = []
        for scope, part in (("cycles 995-1002", table[table.cycle.between(995, 1002)]),
                            ("cycles 1011+", table[table.cycle.ge(1011)])):
            regional.append({"scope": scope, "points": len(part), **prepared.module.metrics(part.SOH_true, part.SOH_pred)})
        pd.DataFrame(regional).to_csv(folder / "regional_metrics.csv", index=False)
    LOG.info("%s arm=%s TEST RMSE=%.6f", prepared.dataset, arm, row["RMSE"])
    return row, table


def plot_results(rows, output, tables=None, dataset=None):
    frame = pd.DataFrame(rows)
    datasets = frame.dataset.drop_duplicates().tolist()
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    x, width = np.arange(len(datasets)), .19
    for ax, metric in zip(axes.flat, METRICS):
        for index, (arm, config) in enumerate(ARMS.items()):
            part = frame.loc[frame.arm.eq(arm)].set_index("dataset")
            ax.bar(x + (index - 1.5) * width, part.loc[datasets, metric], width,
                   color=config["color"], label=f"{arm}: {config['label']}")
        ax.set(title=metric, xticks=x, xticklabels=datasets)
        ax.grid(axis="y", alpha=.2)
        ax.set_axisbelow(True)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="outside upper center", ncol=2, frameon=False)
    fig.savefig(output / "performance_comparison.png", dpi=300)
    plt.close(fig)
    if tables:
        fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
        truth = tables["A"]
        ax.plot(truth.cycle, truth.SOH_true, color="#202428", lw=1.6, label="Measured SOH")
        for arm, table in tables.items():
            ax.plot(table.cycle, table.SOH_pred, color=ARMS[arm]["color"], lw=1.1, label=ARMS[arm]["label"])
        ax.set(title=dataset, xlabel="Cycle", ylabel="SOH")
        ax.legend(frameon=False, fontsize=9)
        ax.grid(alpha=.2)
        fig.savefig(output / "prediction_comparison.png", dpi=300)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
        for arm in ("C", "D"):
            history = pd.read_csv(output / ARMS[arm]["name"] / "search_history.csv")
            ax.plot(history.evaluation, history.best_validation_rmse, label=ARMS[arm]["label"],
                    color=ARMS[arm]["color"])
        ax.set(xlabel="Candidate evaluations", ylabel="Best validation RMSE", title=dataset)
        ax.legend(frameon=False)
        ax.grid(alpha=.2)
        fig.savefig(output / "search_convergence.png", dpi=300)
        plt.close(fig)


def run_dataset(prepared, training, space, cli, device, output):
    folder = output / prepared.dataset
    folder.mkdir(exist_ok=True)
    if (folder / "completion.json").exists():
        return pd.read_csv(folder / "metrics.csv").to_dict("records")
    fixed = {**PAPER_WEATHER, "mlp_learning_rate": PAPER_WEATHER["learning_rate"]}
    save_json(folder / "data_provenance.json", prepared.data)
    fixed_folder = folder / ARMS["B"]["name"]
    if not (fixed_folder / "fit_complete.json").exists():
        LOG.info("%s fixed reference A/B training START", prepared.dataset)
        fitted = fit_pipeline(prepared, fixed, training, cli, device, final=True)
        save_final(folder / ARMS["A"]["name"], fitted, prepared, "A")
        save_final(fixed_folder, fitted, prepared, "B")
        del fitted
        gc.collect()
    cache_path = folder / "candidate_cache.json"
    cache = read_json(cache_path) if cache_path.exists() else {}
    for arm in ("C", "D"):
        destination = folder / ARMS[arm]["name"]
        params = search(prepared, space, training, cli, device, destination, ARMS[arm]["optimizer"], cache)
        if not (destination / "fit_complete.json").exists():
            atomic_json(folder / "progress.json", {"dataset": prepared.dataset, "stage": "final_refit", "arm": arm})
            LOG.info("%s arm=%s selected parameters; final refit START", prepared.dataset, arm)
            fitted = fit_pipeline(prepared, params, training, cli, device, final=True)
            save_final(destination, fitted, prepared, arm)
            del fitted
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    # All four models selected before any held-out test scores are calculated.
    rows, tables = [], {}
    for arm in ARMS:
        row, table = evaluate_arm(prepared, folder / ARMS[arm]["name"], arm, device)
        rows.append(row)
        tables[arm] = table
    a = torch.load(folder / ARMS["A"]["name"] / "best_model.pt", map_location="cpu", weights_only=True)
    b = torch.load(folder / ARMS["B"]["name"] / "best_model.pt", map_location="cpu", weights_only=True)
    for key in a["model_state_dict"]:
        assert torch.equal(a["model_state_dict"][key], b["model_state_dict"][key])
    pd.DataFrame(rows).to_csv(folder / "metrics.csv", index=False, encoding="utf-8-sig")
    plot_results(rows, folder, tables, prepared.dataset)
    atomic_json(folder / "progress.json", {"stage": "complete", "dataset": prepared.dataset})
    save_json(folder / "completion.json", {"complete": True, "dataset": prepared.dataset,
              "fixed_A_B_shared_base_verified": True, "heldout_test_scored_after_all_selection": True})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--population", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=12)
    parser.add_argument("--search-epochs", type=int, default=30)
    parser.add_argument("--search-patience", type=int, default=6)
    parser.add_argument("--final-epochs", type=int, default=100)
    parser.add_argument("--final-patience", type=int, default=15)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--check-only", action="store_true")
    cli = parser.parse_args()
    if len(set(cli.datasets)) != len(cli.datasets):
        parser.error("Duplicate datasets")
    if cli.population < 8 or min(cli.iterations, cli.search_epochs, cli.search_patience,
                                 cli.final_epochs, cli.final_patience) < 1:
        parser.error("Population >= 8; iterations, epochs and patience must be positive")
    if cli.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    residual.MEMORY = 8
    residual.check_synthetic_context()
    residual.LOG.setLevel(logging.WARNING)
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if cli.device == "auto" else cli.device)
    prepared = {dataset: prepare(dataset) for dataset in cli.datasets}
    example_module = next(iter(prepared.values())).module
    space = make_search_space(example_module, continuous_mlp_dropout=True,
                              separate_mlp_learning_rate=True, mlp_dropout_min=.01)
    assert len(space) == 13
    training = read_json(REFERENCE / "run_config.json")["arguments"]
    paths = [Path(__file__), Path(residual.__file__), ROOT / "src/dung_beetle_optimizer.py",
             ROOT / "src/base_training.py",
             ROOT / "src/timebridge_adapter.py",
             ROOT / "src/residual_training.py",
             ROOT / "src/legacy_grn_optimizer.py",
             REFERENCE / "timebridge_backbone.py"]
    settings = {
        "datasets": cli.datasets, "arms": ARMS, "features": FEATURES, "SOH_in_input": True,
        "history": HISTORY, "horizon": HORIZON, "seed": SEED, "residual_count": 8,
        "residual_module": "MLP original inputs + eight completed prediction errors + valid-length flag",
        "split": [.5, .1, .1, .1, .2], "population": cli.population, "iterations": cli.iterations,
        "evaluations_per_optimizer_dataset": cli.population * cli.iterations,
        "search_space": space, "search_dimensions": len(space),
        "fixed_parameters": {**PAPER_WEATHER, "mlp_learning_rate": PAPER_WEATHER["learning_rate"]},
        "fixed_parameter_source": "Existing paper Weather adaptation; not a previous DBO optimum",
        "search_epochs": cli.search_epochs, "search_patience": cli.search_patience,
        "final_epochs": cli.final_epochs, "final_patience": cli.final_patience,
        "optimizer_early_stop": False, "model_training_early_stop": True,
        "fitness": "Full seven-HI model validation RMSE on 70-80%, after MLP training",
        "standard_initialization": "All individuals uniform random",
        "chaotic_initialization": "All individuals Logistic r=4, 100 transient values discarded",
        "shared_warm_start": False, "extra_stagnation_perturbation": False,
        "explicit_population_elite_replacement": False,
        "both_optimizers_keep_personal_and_global_best_records": True,
        "data": {name: item.data for name, item in prepared.items()},
        "device": str(device), "torch_version": str(torch.__version__),
        "torch_threads": torch.get_num_threads(), "logical_cpus": os.cpu_count(),
        "training_args": training, "source_sha256": {path.name: hash_file(path) for path in paths},
    }
    if cli.check_only:
        for dataset, item in prepared.items():
            for positions in (np.random.default_rng(SEED).random((cli.population, len(space))),
                              chaotic_population(SEED, cli.population, len(space))):
                for position in positions:
                    params = decode_parameters(position, space)
                    assert params["ia_layers"] == params["ca_layers"] == 1
                    assert .01 <= params["mlp_dropout"] <= .3
                    assert params["d_model"] % params["n_heads"] == 0
            args = SimpleNamespace(**{**training, **settings["fixed_parameters"], "seed": SEED})
            config = item.adapter.config_for(args, HORIZON, "TimeBridge-Original")
            config.attn_dropout = args.attn_dropout
            seed_all(SEED)
            base = item.module.build_plain_timebridge(config).to(device).eval()
            corrector = residual.make_model(8, args, True, device).eval()
            window = item.values[:HISTORY][None]
            dummy_blocks = np.zeros((len(item.values) - item.bounds[1] - HORIZON + 1, HORIZON), np.float32)
            context = residual.ObservedResidualContext(dummy_blocks, item.bounds[1])
            appended = context(window, np.array([item.bounds[1]]))
            with torch.inference_mode():
                prediction = base(torch.from_numpy(window).to(device), None, None, None)[..., -1]
                correction = corrector(torch.from_numpy(appended).to(device), prediction)
            assert correction.shape == (1, HORIZON) and corrector.net[0].in_features == 97
            assert np.isfinite(item.values).all() and torch.isfinite(correction).all()
            print(f"{dataset}: 7 HIs + SOH; 13D; IA=CA=1; MLP inputs=97; shapes/data/causality passed")
        print(f"Each optimizer evaluates {cli.population} x {cli.iterations} candidates per battery.")
        return
    output = cli.run_dir or cli.output_root / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=cli.run_dir is not None)
    settings_path = output / "experiment_settings.json"
    if settings_path.exists() and read_json(settings_path) != settings:
        raise ValueError("Saved settings differ; choose a new run directory")
    if not settings_path.exists():
        save_json(settings_path, settings)
        archive = output / "source_code"
        archive.mkdir()
        for path in paths:
            shutil.copy2(path, archive / path.name)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", handlers=[
        logging.StreamHandler(), logging.FileHandler(output / "run.log", encoding="utf-8")])
    LOG.info("Output: %s | device=%s | torch_threads=%d", output, device, torch.get_num_threads())
    (output / "消融实验设计.md").write_text(
        "# 七因子＋八条历史残差：模型与DBO消融\n\n"
        "残差校正模块统一指MLP及其8条历史残差输入、有效长度标记，作为一个模块。\n\n"
        "|组别|模型|参数来源|\n|---|---|---|\n"
        "|A|TimeBridge|固定参考参数|\n"
        "|B|TimeBridge＋残差校正模块|与A相同的固定参考参数|\n"
        "|C|TimeBridge＋残差校正模块|标准DBO独立寻参|\n"
        "|D（完整方法）|TimeBridge＋残差校正模块|混沌初始化DBO独立寻参|\n\n"
        "A→B检验整体残差模块；B→C检验标准DBO寻参；C→D检验混沌初始化。"
        "A和B共用同一基础模型权重。C与D使用相同13维范围、预算和候选训练设置，"
        "初始种群全部生成，不注入先前最优参数。\n\n"
        f"各电池单独训练与寻参，种子2004，历史64，直接预测8步。DBO规模{cli.population}×{cli.iterations}，"
        "初始种群计入总预算，不对优化器提前停止；网络训练按验证误差早停。"
        "按时间划分50%基础训练、10%基础选模、10%MLP训练、10%MLP选模及寻参、20%测试。"
        "每次预测只使用已观测历史，误差输入取上一组已完成的H8预测，不足时补零并标记。\n\n"
        "保留HI1、HI3、HI4、HI5、HI8、HI9、HI10和历史SOH；沿用旧DBO版本健康因子，"
        "IC电压插值步长0.005V，不加入峰宽、峰度或额外斜率。测试仅在各模型完成选模后评价。\n",
        encoding="utf-8")
    rows = []
    for item in prepared.values():
        rows.extend(run_dataset(item, training, space, cli, device, output))
        pd.DataFrame(rows).to_csv(output / "all_dataset_metrics.csv", index=False, encoding="utf-8-sig")
        plot_results(rows, output)
    save_json(output / "completion.json", {"complete": True, "datasets": cli.datasets, "arms": list(ARMS)})
    LOG.info("COMPLETED: %s", output)


if __name__ == "__main__":
    main()
