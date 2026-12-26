"""CS2_36: four DBO methods, 4x8 each, continuous MLP dropout in [0, 0.4].

Compare standard DBO, chaotic DBO, chaotic + stagnation recovery, and chaotic
+ multi-elite stealing on the same seven-HI TimeBridge/residual-MLP pipeline.
All four methods are selected before computing any held-out test metrics.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
from pathlib import Path
import shutil
import sys
from datetime import datetime
from time import perf_counter
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import soh_pipeline as experiment
from dung_beetle_optimizer import dung_beetle_optimize
from legacy_stagnation_optimizer import stagnation_dung_beetle_optimize
from legacy_elite_optimizer import multi_elite_dung_beetle_optimize
from base_training import chaotic_population, decode_parameters, make_search_space
from legacy_search_perturbation import local_proposal

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

DATASET = "CS2_36"
OUTPUT_ROOT = ROOT / "results/CS2_36_DBO_methods_dropout0_04_4x8"
LOG = logging.getLogger("cs2_36_dbo_methods")
METHODS = {
    "standard": {"arm": "S", "name": "Standard-DBO-ResidualMLP", "label": "Standard DBO", "color": "#2878b5"},
    "chaotic": {"arm": "C", "name": "Chaotic-DBO-ResidualMLP", "label": "Chaotic DBO", "color": "#248e75"},
    "stagnation": {"arm": "P", "name": "Perturbed-Chaotic-DBO-ResidualMLP", "label": "Chaotic DBO + recovery", "color": "#d19737"},
    "multi_elite": {"arm": "E", "name": "Multi-Elite-Chaotic-DBO-ResidualMLP", "label": "Chaotic DBO + multi-elite", "color": "#bc4148"},
}
for algorithm, config in METHODS.items():
    experiment.ARMS[config["arm"]] = {**config, "optimizer": algorithm, "residual_module": True}


def make_space(module):
    space = make_search_space(module, continuous_mlp_dropout=True,
                              separate_mlp_learning_rate=True, mlp_dropout_min=0.0)
    space["mlp_dropout"] = {"min": 0.0, "max": .4}
    assert len(space) == 13
    return space


def initial_population(algorithm, population, dimensions):
    """Allow independent uniform/multi-elite runs without changing legacy defaults."""
    initialization = METHODS[algorithm].get(
        "initialization", "uniform" if algorithm == "standard" else "logistic")
    if initialization == "uniform":
        return np.random.default_rng(experiment.SEED).random((population, dimensions))
    if initialization == "logistic":
        return chaotic_population(experiment.SEED, population, dimensions)
    raise ValueError(f"Unknown initialization: {initialization}")


def search(prepared, space, training, cli, device, output, algorithm, cache):
    config = METHODS[algorithm]
    folder = output / DATASET / config["name"]
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "search_complete.json").exists():
        return experiment.read_json(folder / "best_parameters.json")["parameters"]
    positions = initial_population(algorithm, cli.population, len(space))
    experiment.save_json(folder / "initial_population.json", {
        "method": algorithm, "seed": experiment.SEED, "injected_candidate": False,
        "initialization": config.get("initialization", "uniform" if algorithm == "standard" else "logistic"),
        "parameter_order": list(space), "positions": positions.tolist(),
        "parameters": [decode_parameters(position, space) for position in positions]})
    records, generation_events, upcoming = [], [], {}
    best = None
    budget = cli.population * cli.iterations

    def objective(position):
        nonlocal best
        step = len(records) + 1
        generation, individual = (step - 1) // cli.population + 1, (step - 1) % cli.population + 1
        params = decode_parameters(position, space)
        assert 0 <= params["mlp_dropout"] <= .4
        key = json.dumps(params, sort_keys=True)
        cached = key in cache
        proposal = upcoming.get((generation, individual), {})
        source = proposal.get("kind", "elite_guided_stealing" if "elite_rank" in proposal else
                              ("initial_population" if generation == 1 else "dbo_update"))
        progress = {"dataset": DATASET, "algorithm": algorithm, "stage": "search", "evaluation": step,
                    "budget": budget, "generation": generation, "individual": individual,
                    "proposal_source": source, "cached": cached, "best_validation_rmse": best,
                    "updated": datetime.now().isoformat()}
        experiment.atomic_json(output / "progress.json", progress)
        experiment.atomic_json(folder / "progress.json", progress)
        LOG.info("%s %s %d/%d START | generation=%d source=%s cached=%s",
                 DATASET, algorithm, step, budget, generation, source, cached)
        started = perf_counter()
        if not cached:
            fitted = None
            try:
                fitted = experiment.fit_pipeline(prepared, params, training, cli, device)
                if not np.isfinite(fitted["fitness"]):
                    raise FloatingPointError("Nonfinite validation RMSE")
                result = {"fitness": fitted["fitness"], "base_epoch": fitted["base_epoch"],
                          "mlp_epoch": fitted["mlp_epoch"], "error": None}
            except (FloatingPointError, torch.cuda.OutOfMemoryError) as exc:
                result = {"fitness": None, "base_epoch": None, "mlp_epoch": None, "error": str(exc)}
                LOG.warning("%s candidate failed: %s", algorithm, exc)
            finally:
                del fitted
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            cache[key] = {**result, "original_fit_seconds": perf_counter() - started}
            experiment.atomic_json(output / DATASET / "candidate_cache.json", cache)
        result = cache[key]
        score = result["fitness"]
        if score is not None and (best is None or score < best):
            best = score
            experiment.atomic_json(folder / "best_so_far.json", {
                "parameters": params, "validation_rmse": score, "evaluation": step})
        records.append({"evaluation": step, "generation": generation, "individual": individual,
                        "proposal_source": source, "stealing_elite_rank": proposal.get("elite_rank"),
                        "cached": cached, **params, **result, "elapsed_seconds": perf_counter() - started,
                        "best_validation_rmse": best})
        pd.DataFrame(records).to_csv(folder / "search_history.csv", index=False, encoding="utf-8-sig")
        completed_progress = {**progress, "candidate_complete": True, "last_fitness": score,
                              "best_validation_rmse": best, "updated": datetime.now().isoformat()}
        experiment.atomic_json(output / "progress.json", completed_progress)
        experiment.atomic_json(folder / "progress.json", completed_progress)
        LOG.info("%s %s %d/%d DONE | validation_RMSE=%s best=%s elapsed=%.1fs",
                 DATASET, algorithm, step, budget, score, best, records[-1]["elapsed_seconds"])
        return score if score is not None else np.inf

    def on_generation(event):
        generation_events.append(event)
        for item in event.get("next_perturbations", []) + event.get("stealing_guidance", []):
            upcoming[(item["generation"], item["individual"])] = item
        experiment.atomic_json(folder / "generation_events.json", {"events": generation_events})
        LOG.info("%s %s generation=%d complete | best=%s", DATASET, algorithm,
                 event["generation"], event["best_validation_rmse"])

    kwargs = dict(population=cli.population, iterations=cli.iterations, seed=experiment.SEED,
                  initial_positions=positions)
    if algorithm in ("standard", "chaotic"):
        position, score = dung_beetle_optimize(objective, len(space), **kwargs,
            initial_position=None, early_stop_patience=None, adaptive_stagnation_patience=None,
            preserve_elite=False, on_generation=lambda generation, value, stale, perturbed: on_generation({
                "generation": generation, "best_validation_rmse": value, "stale_generations": stale}))
        on_generation({"generation": cli.iterations, "best_validation_rmse": float(score)})
    elif algorithm == "stagnation":
        position, score = stagnation_dung_beetle_optimize(objective, len(space), **kwargs,
            stagnation_patience=cli.perturb_patience, min_delta=0.0,
            local_proposal=lambda best, rng, scale: local_proposal(best, rng, scale, space),
            on_generation=on_generation)
    else:
        position, score = multi_elite_dung_beetle_optimize(objective, len(space), **kwargs,
            elite_size=cli.elite_size,
            position_key=lambda candidate: json.dumps(decode_parameters(candidate, space), sort_keys=True),
            on_generation=on_generation)
    assert len(records) == budget
    params = decode_parameters(position, space)
    experiment.save_json(folder / "best_parameters.json", {
        "parameters": params, "validation_rmse": float(score), "objective_calls": len(records),
        "cached_calls": sum(row["cached"] for row in records),
        "distinct_parameters": len({json.dumps({key: row[key] for key in params}, sort_keys=True) for row in records}),
        "perturbation_triggers": sum(bool(event.get("next_perturbations")) for event in generation_events),
        "stealing_guidance_count": sum(len(event.get("stealing_guidance", [])) for event in generation_events)})
    experiment.save_json(folder / "search_complete.json", {"complete": True})
    return params


def plot_results(output, rows, tables):
    destination = output / DATASET
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    for ax, metric in zip(axes.flat, ("RMSE", "MAE", "MAPE", "R2")):
        values = [row[metric] for row in rows]
        bars = ax.bar(np.arange(len(rows)), values, color=[config["color"] for config in METHODS.values()])
        ax.bar_label(bars, fmt="%.6f", fontsize=8, padding=3)
        ax.set(title=metric, xticks=np.arange(len(rows)), xticklabels=[METHODS[row["algorithm"]]["label"] for row in rows])
        ax.tick_params(axis="x", labelrotation=20, labelsize=8)
        if metric == "R2":
            ax.set_ylim(min(0, min(values) * 1.1), max(1.05, max(values) * 1.1))
        else:
            ax.margins(y=.2)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.15)
    fig.savefig(destination / "performance_comparison.png", dpi=300)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    reference = next(iter(tables.values()))
    ax.plot(reference.cycle, reference.SOH_true, color="black", lw=1.7, label="Measured SOH")
    for algorithm, predictions in tables.items():
        np.testing.assert_array_equal(reference.cycle, predictions.cycle)
        np.testing.assert_array_equal(reference.SOH_true, predictions.SOH_true)
        config = METHODS[algorithm]
        ax.plot(predictions.cycle, predictions.SOH_pred, color=config["color"], lw=1.1, label=config["label"])
        fig_one, ax_one = plt.subplots(figsize=(10, 4.5), layout="constrained")
        ax_one.plot(predictions.cycle, predictions.SOH_true, color="black", lw=1.5, label="Measured SOH")
        ax_one.plot(predictions.cycle, predictions.SOH_pred, color=config["color"], lw=1.2, label=config["label"])
        ax_one.set(title=DATASET, xlabel="Cycle", ylabel="SOH")
        ax_one.legend(frameon=False)
        ax_one.grid(alpha=.15)
        fig_one.savefig(destination / config["name"] / "test_predictions.png", dpi=300)
        plt.close(fig_one)
    ax.set(title=DATASET, xlabel="Cycle", ylabel="SOH")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=.15)
    fig.savefig(destination / "prediction_comparison.png", dpi=300)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for config in METHODS.values():
        history = pd.read_csv(destination / config["name"] / "search_history.csv")
        ax.plot(history.evaluation, history.best_validation_rmse, color=config["color"], label=config["label"])
    ax.set(title=DATASET, xlabel="Candidate evaluations", ylabel="Best validation RMSE")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=.15)
    fig.savefig(destination / "search_convergence.png", dpi=300)
    plt.close(fig)


def source_paths(prepared):
    paths = {Path(__file__).resolve(), Path(experiment.__file__).resolve(), Path(prepared.module.__file__).resolve(),
             ROOT / "src/dung_beetle_optimizer.py", ROOT / "src/legacy_stagnation_optimizer.py", ROOT / "src/legacy_elite_optimizer.py",
             experiment.REFERENCE / "run_config.json"}
    for module in list(sys.modules.values()):
        filename = getattr(module, "__file__", None)
        if filename:
            path = Path(filename).resolve()
            if (path.suffix == ".py" and path.is_file() and ROOT in path.parents
                    and not path.relative_to(ROOT).parts[0].startswith(".venv")):
                paths.add(path)
    return sorted(paths)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--population", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--elite-size", type=int, default=3)
    parser.add_argument("--perturb-patience", type=int, default=3)
    parser.add_argument("--search-epochs", type=int, default=30)
    parser.add_argument("--search-patience", type=int, default=6)
    parser.add_argument("--final-epochs", type=int, default=100)
    parser.add_argument("--final-patience", type=int, default=15)
    parser.add_argument("--device", choices=("cpu", "auto", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--check-only", action="store_true")
    cli = parser.parse_args()
    if cli.population < 4 or not 1 <= cli.elite_size <= cli.population or min(
        cli.iterations, cli.perturb_patience, cli.search_epochs, cli.search_patience,
        cli.final_epochs, cli.final_patience) < 1:
        parser.error("Population>=4; elite size<=population; all training/iteration settings positive")
    if cli.threads is not None:
        if cli.threads < 1:
            parser.error("threads must be positive")
        torch.set_num_threads(cli.threads)
    if cli.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if cli.device == "auto" else cli.device)
    experiment.residual.MEMORY = 8
    experiment.residual.check_synthetic_context()
    experiment.residual.LOG.setLevel(logging.WARNING)
    prepared = experiment.prepare(DATASET)
    space = make_space(prepared.module)
    training = experiment.read_json(experiment.REFERENCE / "run_config.json")["arguments"]
    if cli.check_only:
        initial = chaotic_population(experiment.SEED, cli.population, len(space))
        for position in initial:
            params = decode_parameters(position, space)
            assert params["ia_layers"] == params["ca_layers"] == 1
            assert params["d_model"] % params["n_heads"] == 0 and 0 <= params["mlp_dropout"] <= .4
        dropout_index = list(space).index("mlp_dropout")
        for coordinate in (0., 1.):
            position = initial[0].copy()
            position[dropout_index] = coordinate
            assert decode_parameters(position, space)["mlp_dropout"] == .4 * coordinate
        args = SimpleNamespace(**{**training, **decode_parameters(initial[0], space), "seed": experiment.SEED})
        config = prepared.adapter.config_for(args, 8, "TimeBridge-Original")
        config.attn_dropout = args.attn_dropout
        base = prepared.module.build_plain_timebridge(config).to(device).eval()
        corrector = experiment.residual.make_model(8, args, True, device).eval()
        window = prepared.values[:64][None]
        context = experiment.residual.ObservedResidualContext(
            np.zeros((len(prepared.values) - prepared.bounds[1] - 7, 8), np.float32), prepared.bounds[1])
        with torch.inference_mode():
            baseline = base(torch.from_numpy(window).to(device), None, None, None)[..., -1]
            prediction = corrector(torch.from_numpy(context(window, [prepared.bounds[1]])).to(device), baseline)
        assert prediction.shape == (1, 8) and torch.isfinite(prediction).all()
        assert corrector.net[0].in_features == 97
        for config in METHODS.values():
            print(f"{config['label']}: CS2_36; {cli.population}x{cli.iterations}={cli.population*cli.iterations} "
                  "evaluations; 13D; continuous MLP Dropout [0,0.4]; L64/H8; inputs=97 OK")
        print("No training performed.")
        return
    paths = source_paths(prepared)
    settings = {"dataset": DATASET, "methods": METHODS, "features": experiment.FEATURES,
        "history": 64, "horizon": 8, "residual_count": 8, "SOH_in_input": True, "seed": experiment.SEED,
        "split": [.5, .1, .1, .1, .2], "population": cli.population, "iterations": cli.iterations,
        "evaluations_per_method": cli.population * cli.iterations,
        "total_evaluations": len(METHODS) * cli.population * cli.iterations,
        "search_dimensions": len(space), "search_space": space,
        "mlp_dropout_fixed": False, "elite_size": cli.elite_size, "perturb_patience": cli.perturb_patience,
        "initial_candidate_injected": False, "shared_candidate_cache": True,
        "fitness": "Full residual model validation RMSE on 70-80%; all methods selected before test scoring",
        "search_epochs": cli.search_epochs, "search_patience": cli.search_patience,
        "final_epochs": cli.final_epochs, "final_patience": cli.final_patience,
        "optimizer_early_stop": False, "model_training_early_stop": True,
        "training_args": training, "data": prepared.data, "device": str(device),
        "torch_threads": torch.get_num_threads(), "torch_version": str(torch.__version__),
        "logical_cpus": os.cpu_count(),
        "source_sha256": {str(path.relative_to(ROOT)): experiment.hash_file(path) for path in paths}}
    output = (cli.run_dir or cli.output_root / datetime.now().strftime("%Y%m%d_%H%M%S_%f")).resolve()
    output.mkdir(parents=True, exist_ok=cli.run_dir is not None)
    if (output / "experiment_settings.json").exists():
        if experiment.read_json(output / "experiment_settings.json") != settings:
            raise ValueError("Saved data/source/settings differ; choose a new directory")
    else:
        experiment.save_json(output / "experiment_settings.json", settings)
        manifest = {}
        for path in paths:
            destination = output / "source_code" / f"{experiment.hash_file(path)[:10]}_{path.name}"
            destination.parent.mkdir(exist_ok=True)
            shutil.copy2(path, destination)
            manifest[str(path.relative_to(ROOT))] = destination.name
        experiment.save_json(output / "source_code/manifest.json", manifest)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", handlers=[
        logging.StreamHandler(), logging.FileHandler(output / "run.log", encoding="utf-8")])
    LOG.info("Output: %s | CS2_36 | continuous MLP Dropout 0-0.4 | %dx%d per method | device=%s threads=%d",
             output, cli.population, cli.iterations, device, torch.get_num_threads())
    if (output / "completion.json").exists():
        LOG.info("Already complete: %s", output / "metrics.csv")
        return
    dataset_folder = output / DATASET
    dataset_folder.mkdir(exist_ok=True)
    experiment.save_json(dataset_folder / "data_provenance.json", prepared.data)
    cache_path = dataset_folder / "candidate_cache.json"
    cache = experiment.read_json(cache_path) if cache_path.exists() else {}
    for algorithm, config in METHODS.items():
        params = search(prepared, space, training, cli, device, output, algorithm, cache)
        folder = dataset_folder / config["name"]
        if not (folder / "fit_complete.json").exists():
            experiment.atomic_json(output / "progress.json", {
                "dataset": DATASET, "algorithm": algorithm, "stage": "final_refit"})
            fitted = experiment.fit_pipeline(prepared, params, training, cli, device, final=True)
            experiment.save_final(folder, fitted, prepared, config["arm"])
            del fitted
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    rows, tables = [], {}
    for algorithm, config in METHODS.items():
        folder = dataset_folder / config["name"]
        row, table = experiment.evaluate_arm(prepared, folder, config["arm"], device)
        row = {**row, "algorithm": algorithm}
        rows.append(row)
        tables[algorithm] = table
        pd.DataFrame([row]).to_csv(folder / "metrics.csv", index=False, encoding="utf-8-sig")
        experiment.save_json(folder / "completion.json", {"complete": True, "dataset": DATASET, "algorithm": algorithm})
    for destination in (output / "metrics.csv", dataset_folder / "metrics.csv"):
        pd.DataFrame(rows).to_csv(destination, index=False, encoding="utf-8-sig")
    plot_results(output, rows, tables)
    experiment.atomic_json(output / "progress.json", {"dataset": DATASET, "stage": "complete"})
    experiment.save_json(output / "completion.json", {"complete": True, "dataset": DATASET,
        "methods": list(METHODS), "all_methods_selected_before_test": True})
    LOG.info("COMPLETED: %s", output)


if __name__ == "__main__":
    main()
