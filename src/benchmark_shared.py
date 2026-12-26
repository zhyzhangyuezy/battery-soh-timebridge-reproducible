"""Twenty baselines independently tuned on four CS2 cells by multi-elite chaotic DBO.

Seven HIs + observed SOH; L64/H8; seed 2004; chronological 70/10/20;
preprocessing statistics fit on the first 50%, matching the proposed model.
Each model/cell has its own search space, 8x12 evaluations, cache and weights.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import baseline_models as models
from forecast_adapter import SOURCE_ROOT
from legacy_elite_optimizer import multi_elite_dung_beetle_optimize
from benchmark_protocol import SOURCE, seed_all, scores, plot_prediction

DATASETS = ("CS2_35", "CS2_36", "CS2_37", "CS2_38")
FEATURES = ["HI1", "HI3", "HI4", "HI5", "HI8", "HI9", "HI10"]
HISTORY, HORIZON = 64, 8
RESULT_ROOT = ROOT / "results/CS2_twenty_multi_elite_sevenHI_L64_H8_seed2004"
PAPER_REFERENCE = ROOT / "reference/seed_2004"
PROPOSED_NAME = "TimeBridge + Residual MLP (chaotic DBO)"
LOG = logging.getLogger("twenty_multi_elite")


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reference_folder(dataset):
    return PAPER_REFERENCE / dataset / "Chaotic-DBO-ResidualMLP"

def block_samples(values, origins, end):
    origins = np.asarray(origins, dtype=int)
    x = np.stack([values[origin - HISTORY:origin] for origin in origins])
    rows = origins[:, None] + np.arange(HORIZON)
    mask = rows < end
    y = np.zeros(rows.shape, np.float32)
    y[mask] = values[rows[mask], -1]
    assert (origins - HISTORY >= 0).all() and (origins < end).all()
    return x, y, mask.astype(np.float32)


def prepare(dataset):
    path = SOURCE[dataset]
    reference = read_json(reference_folder(dataset) / "run_config.json")
    if file_hash(path) != reference["data"]["sha256"]:
        raise ValueError(f"{dataset}: archived health-factor file changed")
    frame = pd.read_csv(path)
    frame = frame.loc[~frame.cycle.isin(reference["data"]["excluded_cycles"])].reset_index(drop=True)
    frame = frame[["cycle", *FEATURES, "SOH"]].copy()
    if not frame.cycle.is_unique or not frame.cycle.is_monotonic_increasing or not np.isfinite(frame.SOH).all():
        raise ValueError(f"{dataset}: invalid cycle ordering or SOH")
    n = len(frame)
    scale_end, train_end, test_start = int(n * .5), int(n * .7), int(n * .8)
    assert [scale_end, train_end, test_start] == [reference["bounds"][i] for i in (0, 2, 3)]
    data = frame[[*FEATURES, "SOH"]].replace([np.inf, -np.inf], np.nan)
    if data.iloc[:scale_end].isna().all().any():
        raise ValueError(f"{dataset}: a calibration feature is completely missing")
    fill = data.iloc[:scale_end].median()
    filled = data.ffill().fillna(fill)
    mean = filled.iloc[:scale_end].mean().to_numpy(float)
    std = filled.iloc[:scale_end].std(ddof=0).to_numpy(float)
    std[std < 1e-8] = 1.
    preprocessing = {"columns": [*FEATURES, "SOH"], "fill": fill.tolist(), "mean": mean.tolist(), "std": std.tolist()}
    for name in ("fill", "mean", "std"):
        np.testing.assert_allclose(preprocessing[name], reference["preprocessing"][name], rtol=1e-12, atol=1e-12)
    values = ((filled.to_numpy(float) - mean) / std).astype(np.float32)
    assert np.isfinite(values).all()
    train_origins = np.arange(HISTORY, train_end - HORIZON + 1)
    validation_origins = np.arange(train_end, test_start, HORIZON)
    train = block_samples(values, train_origins, train_end)
    validation = block_samples(values, validation_origins, test_start)
    assert train[2].all()
    assert train_origins[-1] + HORIZON <= train_end <= validation_origins[0]
    return SimpleNamespace(dataset=dataset, path=path, frame=frame, values=values, train=train,
        validation=validation, train_end=train_end, test_start=test_start, scale_end=scale_end,
        preprocessing=preprocessing, mean=mean, std=std, data=reference["data"],
        validation_origins=validation_origins)


def predict(model, x, name, params, device):
    if name in models.TABULAR:
        with joblib.parallel_backend("threading"):
            result = np.asarray(model.predict(x.reshape(len(x), -1)), dtype=np.float32)
    else:
        model.eval()
        with torch.inference_mode():
            result = np.concatenate([model(part.to(device)).cpu().numpy()
                for part in torch.from_numpy(x).split(params["batch_size"])])
    if result.shape != (len(x), HORIZON) or not np.isfinite(result).all():
        raise FloatingPointError(f"{name}: invalid forecast shape/values: {result.shape}")
    return result


def validation_mse(prediction, validation):
    _, y, mask = validation
    return float(np.sum(np.square(prediction.astype(float) - y) * mask) / mask.sum())


def fit(name, params, prepared, cli, device, final=False, progress=None):
    seed_all(cli.seed, torch)
    x, y, _ = prepared.train
    vx = prepared.validation[0]
    if name in models.TABULAR:
        model = models.build_tabular(name, params, cli.seed, cli.tree_threads)
        with joblib.parallel_backend("threading"):
            model.fit(x.reshape(len(x), -1), y)
        loss = validation_mse(predict(model, vx, name, params, device), prepared.validation)
        return model, float(np.sqrt(loss) * prepared.std[-1]), None, []
    model = models.build_network(name, params, channels=x.shape[-1]).to(device)
    loader = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)),
        batch_size=params["batch_size"], shuffle=True, num_workers=0,
        generator=torch.Generator().manual_seed(cli.seed))
    optimizer = torch.optim.AdamW(model.parameters(), lr=params["learning_rate"], weight_decay=1e-4)
    max_epochs = cli.final_epochs if final else cli.search_epochs
    patience = cli.final_patience if final else cli.search_patience
    best_loss, best_epoch, best_state, stale = np.inf, None, None, 0
    history = []
    for epoch in range(1, max_epochs + 1):
        model.train()
        train_sum = 0.
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad(set_to_none=True)
            output = model(bx)
            if output.shape != by.shape:
                raise ValueError(f"{name}: output {output.shape} differs from target {by.shape}")
            loss = (output - by).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{name}: nonfinite training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            train_sum += float(loss.detach()) * len(bx)
        value = validation_mse(predict(model, vx, name, params, device), prepared.validation)
        history.append({"epoch": epoch, "train_mse_scaled": train_sum / len(x), "validation_mse_scaled": value})
        if np.isfinite(value) and value < best_loss:
            best_loss, best_epoch, stale = value, epoch, 0
            best_state = {key: item.detach().cpu().clone() for key, item in model.state_dict().items()}
        else:
            stale += 1
        if epoch == 1 or epoch % 10 == 0 or stale >= patience:
            LOG.info("%s %s %s epoch=%d/%d best_epoch=%s val_RMSE=%.6f", prepared.dataset,
                name, "final" if final else "search", epoch, max_epochs, best_epoch, np.sqrt(value) * prepared.std[-1])
        if progress is not None:
            progress(epoch, max_epochs)
        if stale >= patience:
            break
    if best_state is None:
        raise FloatingPointError(f"{name}: no trained finite checkpoint")
    model.load_state_dict(best_state)
    return model.eval(), float(np.sqrt(best_loss) * prepared.std[-1]), best_epoch, history


def chaotic_population(seed, population, dimensions):
    value = float(np.random.default_rng(seed).uniform(.1, .9))
    sequence = []
    for i in range(100 + population * dimensions):
        value = 4 * value * (1 - value)
        if i >= 100:
            sequence.append(value)
    positions = np.clip(np.asarray(sequence).reshape(population, dimensions), 1e-6, 1 - 1e-6)
    if not np.isfinite(positions).all() or np.unique(positions).size < population:
        raise ValueError("Degenerate chaotic population")
    return positions


def search(name, prepared, cli, device, folder, output):
    if (folder / "search_complete.json").exists():
        return read_json(folder / "best_parameters.json")["parameters"]
    space = models.search_space(name)
    positions = chaotic_population(cli.seed, cli.population, len(space))
    write_json(folder / "initial_population.json", {"seed": cli.seed, "parameter_order": list(space),
        "positions": positions.tolist(), "parameters": [models.decode(p, space) for p in positions],
        "method": "Logistic r=4, 100 burn-in", "injected_candidate": False})
    cache_path = folder / "candidate_cache.json"
    cache = read_json(cache_path) if cache_path.exists() else {}
    records, events = [], []
    best = None

    def objective(position):
        nonlocal best
        params = models.decode(position, space)
        key = json.dumps(params, sort_keys=True)
        step = len(records) + 1
        cached = key in cache
        status = {"dataset": prepared.dataset, "model": name, "stage": "search",
            "evaluation": step, "budget": cli.population * cli.iterations,
            "generation": (step - 1) // cli.population + 1, "individual": (step - 1) % cli.population + 1,
            "cached": cached, "best_validation_rmse": best}
        write_json(output / "progress.json", status)
        LOG.info("%s %s candidate=%d/%d START cached=%s", prepared.dataset, name, step,
                 cli.population * cli.iterations, cached)
        started = perf_counter()
        if not cached:
            fitted = None
            try:
                fitted, fitness, epoch, _ = fit(name, params, prepared, cli, device,
                    progress=lambda epoch, maximum: write_json(output / "progress.json",
                        {**status, "training_epoch": epoch, "max_training_epochs": maximum}))
                if not np.isfinite(fitness):
                    raise FloatingPointError("Nonfinite validation fitness")
                result = {"fitness": fitness, "best_epoch": epoch, "error": None}
            except (FloatingPointError, MemoryError, torch.cuda.OutOfMemoryError) as exc:
                result = {"fitness": None, "best_epoch": None, "error": str(exc)}
                LOG.warning("Candidate failed: %s", exc)
            finally:
                del fitted
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            cache[key] = {**result, "original_fit_seconds": perf_counter() - started}
            write_json(cache_path, cache)
        result = cache[key]
        value = result["fitness"]
        if value is not None and (best is None or value < best):
            best = value
            write_json(folder / "best_so_far.json", {"parameters": params, "validation_rmse": value})
        records.append({"evaluation": step, "generation": status["generation"], "cached": cached,
            **params, **result, "best_validation_rmse": best, "elapsed_seconds": perf_counter() - started})
        pd.DataFrame(records).to_csv(folder / "search_history.csv", index=False, encoding="utf-8-sig")
        write_json(output / "progress.json", {**status, "candidate_complete": True,
                   "best_validation_rmse": best, "last_fitness": value})
        LOG.info("%s %s candidate=%d/%d DONE val_RMSE=%s best=%s %.1fs", prepared.dataset, name,
                 step, cli.population * cli.iterations, value, best, perf_counter() - started)
        return value if value is not None else np.inf

    def on_generation(event):
        events.append(event)
        write_json(folder / "elite_archive_history.json", {"generations": events})

    position, fitness = multi_elite_dung_beetle_optimize(objective, len(space),
        population=cli.population, iterations=cli.iterations, seed=cli.seed, initial_positions=positions,
        elite_size=cli.elite_size,
        position_key=lambda value: json.dumps(models.decode(value, space), sort_keys=True), on_generation=on_generation)
    assert len(records) == cli.population * cli.iterations
    params = models.decode(position, space)
    write_json(folder / "best_parameters.json", {"parameters": params, "search_space": space,
        "search_dimensions": len(space), "validation_rmse": float(fitness), "objective_calls": len(records),
        "cached_calls": sum(row["cached"] for row in records), "distinct_parameters": len(cache)})
    write_json(folder / "search_complete.json", {"complete": True})
    return params


def test_predictions(name, model, params, prepared, device):
    origins = np.arange(prepared.test_start, len(prepared.frame), HORIZON)
    x, _, _ = block_samples(prepared.values, origins, len(prepared.frame))
    prediction = predict(model, x, name, params, device).reshape(-1)[:len(prepared.frame) - prepared.test_start]
    prediction = prediction.astype(float) * prepared.std[-1] + prepared.mean[-1]
    cycles = prepared.frame.cycle.to_numpy()
    count = len(prediction)
    return pd.DataFrame({"forecast_origin_row": np.repeat(origins, HORIZON)[:count],
        "last_observed_cycle": np.repeat(cycles[origins - 1], HORIZON)[:count],
        "cycle": cycles[prepared.test_start:], "horizon_step": np.arange(count) % HORIZON + 1,
        "SOH_true": prepared.frame.SOH.to_numpy()[prepared.test_start:], "SOH_pred": prediction})


def run_one(name, prepared, cli, device, output):
    folder = output / prepared.dataset / name
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "completion.json").exists():
        LOG.info("Skip completed %s %s", prepared.dataset, name)
        return read_json(folder / "metrics.json")
    started = perf_counter()
    params = search(name, prepared, cli, device, folder, output)
    status = {"dataset": prepared.dataset, "model": name, "stage": "final_refit"}
    write_json(output / "progress.json", status)
    model, val_rmse, epoch, history = fit(name, params, prepared, cli, device, final=True,
        progress=lambda epoch, maximum: write_json(output / "progress.json",
            {**status, "training_epoch": epoch, "max_training_epochs": maximum}))
    if name in models.TABULAR:
        joblib.dump(model, folder / "model.joblib")
    else:
        torch.save({"state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "model": name, "parameters": params, "history": HISTORY, "horizon": HORIZON,
            "input_channels": 8, "preprocessing": prepared.preprocessing, "best_epoch": epoch}, folder / "model.pt")
        pd.DataFrame(history).to_csv(folder / "training_history.csv", index=False)
    write_json(folder / "model_config.json", {"model": name, "parameters": params,
        "backbone_config": getattr(model, "config", None), "input_channels": 8,
        "target": "Absolute SOH in shared scaler units; direct H8", "best_epoch": epoch,
        "final_validation_rmse": val_rmse, "max_epochs": cli.final_epochs,
        "patience": cli.final_patience, "loss": "MSE" if name not in models.TABULAR else "estimator native",
        "architecture": str(model)})
    write_json(output / "progress.json", {"dataset": prepared.dataset, "model": name, "stage": "test_evaluation"})
    table = test_predictions(name, model, params, prepared, device)
    # Check exact alignment with the archived proposed method, only after model selection.
    reference = pd.read_csv(reference_folder(prepared.dataset) / "test_predictions.csv")
    for column in ("cycle", "horizon_step", "forecast_origin_row", "last_observed_cycle"):
        np.testing.assert_array_equal(table[column], reference[column])
    np.testing.assert_allclose(table.SOH_true, reference.SOH_true, rtol=0, atol=1e-12)
    row = {"dataset": prepared.dataset, "model": name, "seed": cli.seed,
        "group": "classic" if name in models.CLASSIC else "recent", "history": HISTORY, "horizon": HORIZON,
        "test_points": len(table), "validation_RMSE": val_rmse, "best_epoch": epoch,
        "elapsed_seconds": perf_counter() - started, **scores(table.SOH_true, table.SOH_pred)}
    table.to_csv(folder / "test_predictions.csv", index=False, encoding="utf-8-sig")
    plot_prediction(table, prepared.dataset, name, folder)
    write_json(folder / "metrics.json", row)
    write_json(folder / "completion.json", {"complete": True, "dataset": prepared.dataset, "model": name})
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    LOG.info("%s %s COMPLETE TEST RMSE=%.8f", prepared.dataset, name, row["RMSE"])
    return row


def report(rows, output, seed):
    data = pd.DataFrame(rows)
    data.to_csv(output / "all_dataset_metrics.csv", index=False, encoding="utf-8-sig")
    combined = list(rows)
    for dataset in data.dataset.unique():
        config = read_json(reference_folder(dataset) / "run_config.json")
        if config["seed"] == seed:
            row = read_json(reference_folder(dataset) / "metrics.json")
            combined.append({**row, "model": PROPOSED_NAME, "group": "proposed"})
    all_data = pd.DataFrame(combined)
    all_data.to_csv(output / "comparison_with_proposed.csv", index=False, encoding="utf-8-sig")
    for dataset, subset in all_data.groupby("dataset", sort=False):
        folder = output / dataset
        subset.sort_values("RMSE").to_csv(folder / "performance_comparison.csv", index=False, encoding="utf-8-sig")
        fig, axes = plt.subplots(2, 2, figsize=(15, 13), layout="constrained")
        for ax, metric in zip(axes.flat, ("RMSE", "MAE", "MAPE", "R2")):
            ordered = subset.sort_values(metric, ascending=metric != "R2")
            colors = ["#bc4148" if group == "proposed" else "#2878b5" for group in ordered.group]
            ax.barh(ordered.model, ordered[metric], color=colors)
            ax.invert_yaxis()
            ax.set_title(metric)
            ax.grid(axis="x", alpha=.15)
            ax.set_axisbelow(True)
        fig.suptitle(dataset)
        fig.savefig(folder / "performance_comparison.png", dpi=220)
        plt.close(fig)


def check_sources():
    manifest = read_json(SOURCE_ROOT / "source_manifest.json")
    for relative, expected in manifest["sha256"].items():
        if file_hash(SOURCE_ROOT / relative) != expected:
            raise ValueError(f"Pinned recent-model source changed: {relative}")
    return manifest


def check_models(cli, device):
    for name in cli.models:
        if name in models.TABULAR:
            params = models.decode(np.full(len(models.search_space(name)), .5), models.search_space(name))
            model = models.build_tabular(name, params, cli.seed, cli.tree_threads)
            assert model is not None
            LOG.info("CHECK %s constructor/search range OK", name)
            continue
        space = models.search_space(name)
        candidates = [models.decode(np.zeros(len(space)), space), models.decode(np.ones(len(space)), space),
                      models.decode(chaotic_population(cli.seed, cli.population, len(space))[0], space)]
        for index, params in enumerate(candidates):
            seed_all(cli.seed, torch)
            model = models.build_network(name, params).to(device)
            x = torch.randn(2, HISTORY, 8, device=device)
            y = model(x)
            assert y.shape == (2, HORIZON) and torch.isfinite(y).all(), name
            y.square().mean().backward()
            assert any(parameter.grad is not None for parameter in model.parameters())
            assert all(torch.isfinite(parameter.grad).all() for parameter in model.parameters() if parameter.grad is not None), name
            del model, y, x
            gc.collect()
        LOG.info("CHECK %s lower/upper/chaotic configuration forward/backward OK", name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--models", nargs="+", choices=models.MODELS, default=list(models.MODELS))
    parser.add_argument("--population", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=12)
    parser.add_argument("--elite-size", type=int, default=3)
    parser.add_argument("--seed", type=int, default=2004)
    parser.add_argument("--search-epochs", type=int, default=30)
    parser.add_argument("--search-patience", type=int, default=6)
    parser.add_argument("--final-epochs", type=int, default=100)
    parser.add_argument("--final-patience", type=int, default=15)
    parser.add_argument("--threads", type=int, help="Default retains the environment's PyTorch thread setting")
    parser.add_argument("--tree-threads", type=int, help="Default matches PyTorch threads")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--run-dir", type=Path, default=RESULT_ROOT)
    parser.add_argument("--check-only", action="store_true", help="Validate data and model shapes; do not fit benchmark models")
    cli = parser.parse_args()
    if (len(set(cli.datasets)) != len(cli.datasets) or len(set(cli.models)) != len(cli.models)
        or cli.population < 4 or not 1 <= cli.elite_size <= cli.population
        or min(cli.iterations, cli.search_epochs, cli.search_patience, cli.final_epochs, cli.final_patience) < 1):
        parser.error("Invalid or duplicated model/dataset settings")
    if cli.threads is not None:
        if cli.threads < 1:
            parser.error("threads must be positive")
        torch.set_num_threads(cli.threads)
    cli.tree_threads = cli.tree_threads or torch.get_num_threads()
    if cli.tree_threads < 1:
        parser.error("tree-threads must be positive")
    if cli.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if cli.device == "auto" else cli.device)
    manifest = check_sources()
    prepared = {name: prepare(name) for name in cli.datasets}
    if cli.check_only:
        logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
        for item in prepared.values():
            LOG.info("CHECK %s rows=%d train_end=%d test_start=%d scaler_rows=%d: shared preprocessing/alignment OK",
                item.dataset, len(item.frame), item.train_end, item.test_start, item.scale_end)
        check_models(cli, device)
        print("CHECKS PASSED. No hyperparameter search or benchmark training was started.")
        return
    output = cli.run_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    paths = [Path(__file__).resolve(), Path(models.__file__).resolve(), ROOT / "src/legacy_elite_optimizer.py",
             ROOT / "src/forecast_adapter.py", ROOT / "src/benchmark_protocol.py"]
    config = {"datasets": cli.datasets, "models": cli.models, "features": FEATURES, "SOH_in_input": True,
        "history": HISTORY, "horizon": HORIZON, "target": "absolute SOH; direct multistep",
        "split": [.7, .1, .2], "preprocessing_fit_fraction": .5,
        "test_update_interval": HORIZON, "seed": cli.seed, "population": cli.population,
        "iterations": cli.iterations, "elite_size": cli.elite_size,
        "evaluations_per_model_dataset": cli.population * cli.iterations,
        "total_evaluations": len(cli.datasets) * len(cli.models) * cli.population * cli.iterations,
        "optimizer": "Logistic r=4, burn-in100; multi-elite DBO; rank-weighted stealing; no perturbation",
        "search_spaces": {name: models.search_space(name) for name in cli.models},
        "search_epochs": cli.search_epochs, "search_patience": cli.search_patience,
        "final_epochs": cli.final_epochs, "final_patience": cli.final_patience,
        "cross_battery_transfer": False, "baseline_residual_MLP": False,
        "source_data": {name: item.data for name, item in prepared.items()},
        "source_sha256": {str(path.relative_to(ROOT)): file_hash(path) for path in paths},
        "model_source_commit": manifest["commit"], "model_source_sha256": manifest["sha256"],
        "device": str(device), "torch_threads": torch.get_num_threads(), "tree_threads": cli.tree_threads,
        "torch_version": str(torch.__version__)}
    config_path = output / "experiment_settings.json"
    if config_path.exists():
        if read_json(config_path) != config:
            parser.error("Existing run settings/source/data differ. Use a new --run-dir.")
    else:
        write_json(config_path, config)
        for path in paths:
            destination = output / "source_code" / path.name
            destination.parent.mkdir(exist_ok=True)
            shutil.copy2(path, destination)
        write_json(output / "environment.json", {"python": sys.version, "logical_cpus": os.cpu_count(),
            "packages": {package: importlib.metadata.version(package) for package in
                ("torch", "numpy", "pandas", "scipy", "scikit-learn", "xgboost", "joblib", "matplotlib")}})
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", handlers=[
        logging.StreamHandler(sys.stdout), logging.FileHandler(output / "run.log", encoding="utf-8")])
    LOG.info("Output: %s | %d models x %d cells | %dx%d | device=%s threads=%d",
             output, len(cli.models), len(cli.datasets), cli.population, cli.iterations, device, torch.get_num_threads())
    rows, failures = [], []
    for item in prepared.values():
        write_json(output / item.dataset / "preprocessing.json", {**item.preprocessing,
            "fitted_rows": item.scale_end, "train_end": item.train_end, "test_start": item.test_start})
        for name in cli.models:
            try:
                rows.append(run_one(name, item, cli, device, output))
                report(rows, output, cli.seed)
            except Exception as exc:
                LOG.exception("FAILED %s %s", item.dataset, name)
                failures.append({"dataset": item.dataset, "model": name, "error": repr(exc)})
                write_json(output / "failures.json", {"failures": failures})
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
    complete = not failures and len(rows) == len(cli.models) * len(cli.datasets)
    write_json(output / "completion.json", {"complete": complete, "completed_models": len(rows),
        "expected_models": len(cli.models) * len(cli.datasets), "failures": failures})
    write_json(output / "progress.json", {"stage": "complete" if complete else "finished_with_failures",
        "completed_models": len(rows), "failed_models": len(failures)})
    LOG.info("FINISHED completed=%d failed=%d | %s", len(rows), len(failures), output)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
