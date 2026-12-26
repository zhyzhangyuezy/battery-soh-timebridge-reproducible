"""Local single-method search: chaotic DBO + stagnation recovery, L64/H8.

Seven HIs + observed SOH; residual MLP includes eight observed past errors.
Each battery is tuned independently in the existing 13D space. No ablation,
cross-battery transfer, rolling-origin cross-validation, or test-set selection.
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
from legacy_stagnation_optimizer import stagnation_dung_beetle_optimize
from base_training import chaotic_population, decode_parameters, make_search_space
from legacy_grn_optimizer import options

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ARM = "P"
MODEL = "Perturbed-Chaotic-DBO-ResidualMLP"
OUTPUT_ROOT = ROOT / "results/CS2_seven_HIs_past8_perturbed_chaotic_DBO"
LOG = logging.getLogger("perturbed_chaotic_dbo")
experiment.ARMS[ARM] = {
    "name": MODEL, "label": "Perturbed chaotic DBO + residual MLP",
    "optimizer": "chaotic_stagnation", "residual_module": True, "color": "#248e75",
}


def local_proposal(best, rng, scale, space):
    """Mutate 2-4 coordinates, respecting conditional categorical choices."""
    proposal = best.copy()
    count = int(rng.integers(2, min(4, len(best)) + 1))
    indices = sorted(int(index) for index in rng.choice(len(best), count, replace=False))
    entries = list(space.items())
    for index in indices:
        name, bounds = entries[index]
        if isinstance(bounds, list):
            params = decode_parameters(proposal, space)
            choices = options(name, bounds, params)
            if len(choices) > 1:
                current = min(int(proposal[index] * len(choices)), len(choices) - 1)
                other = int(rng.integers(len(choices) - 1))
                other += other >= current
                proposal[index] = (other + .5) / len(choices)
        else:
            # Coordinates already express learning rates in log space.
            value = proposal[index] + scale * rng.normal()
            proposal[index] = 1 - abs(value % 2 - 1)
    return proposal, indices


def search(prepared, space, training, cli, device, folder):
    selected = folder / "best_parameters.json"
    if selected.exists() and (folder / "search_complete.json").exists():
        return experiment.read_json(selected)["parameters"]
    positions = chaotic_population(experiment.SEED, cli.population, len(space))
    experiment.save_json(folder / "initial_population.json", {
        "seed": experiment.SEED, "method": "Logistic r=4, 100 burn-in",
        "first_candidate_injected": False, "parameter_order": list(space),
        "positions": positions.tolist(),
        "parameters": [decode_parameters(position, space) for position in positions],
    })
    cache_path = folder / "candidate_cache.json"
    cache = experiment.read_json(cache_path) if cache_path.exists() else {}
    records, generations, perturbations, upcoming = [], [], [], {}
    global_best = None
    budget = cli.population * cli.iterations

    def objective(position):
        nonlocal global_best
        step = len(records) + 1
        generation, individual = (step - 1) // cli.population + 1, (step - 1) % cli.population + 1
        source = upcoming.get((generation, individual),
                              "chaotic_initialization" if generation == 1 else "dbo_update")
        params = decode_parameters(position, space)
        key = json.dumps(params, sort_keys=True)
        cached = key in cache
        progress = {"dataset": prepared.dataset, "stage": "search", "evaluation": step,
                    "budget": budget, "generation": generation, "individual": individual,
                    "proposal_source": source, "cached": cached,
                    "best_validation_rmse": global_best, "updated": datetime.now().isoformat()}
        experiment.atomic_json(folder / "progress.json", progress)
        LOG.info("%s %d/%d START | generation=%d source=%s cached=%s",
                 prepared.dataset, step, budget, generation, source, cached)
        begin = perf_counter()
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
                LOG.warning("%s failed candidate: %s", prepared.dataset, exc)
            finally:
                del fitted
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            cache[key] = {**result, "original_fit_seconds": perf_counter() - begin}
            experiment.atomic_json(cache_path, cache)
        result = cache[key]
        value = result["fitness"]
        if value is not None and (global_best is None or value < global_best):
            global_best = value
            experiment.atomic_json(folder / "best_so_far.json", {
                "parameters": params, "validation_rmse": value, "evaluation": step})
        records.append({"evaluation": step, "generation": generation, "individual": individual,
                        "proposal_source": source, "cached": cached, **params, **result,
                        "elapsed_seconds": perf_counter() - begin, "best_validation_rmse": global_best})
        pd.DataFrame(records).to_csv(folder / "search_history.csv", index=False, encoding="utf-8-sig")
        experiment.atomic_json(folder / "progress.json", {**progress, "candidate_complete": True,
                               "best_validation_rmse": global_best, "last_fitness": value})
        LOG.info("%s %d/%d DONE | validation_RMSE=%s best=%s elapsed=%.1fs",
                 prepared.dataset, step, budget, value, global_best, records[-1]["elapsed_seconds"])
        return value if value is not None else np.inf

    def on_generation(event):
        changed = event["next_perturbations"]
        generations.append({key: value for key, value in event.items() if key != "next_perturbations"})
        generations[-1]["perturbed_next_count"] = len(changed)
        pd.DataFrame(generations).to_csv(folder / "generation_history.csv", index=False, encoding="utf-8-sig")
        for item in changed:
            upcoming[(item["generation"], item["individual"])] = item["kind"]
            perturbations.append({"trigger_generation": event["generation"], **item,
                                  "changed_search_coordinates": [list(space)[i]
                                      for i in item["changed_dimension_indices"]],
                                  "parameters": decode_parameters(item["position"], space)})
        experiment.atomic_json(folder / "perturbation_events.json", {"events": perturbations})
        LOG.info("%s generation=%d best=%.8f stale=%d next_perturbed=%d",
                 prepared.dataset, event["generation"], event["best_validation_rmse"],
                 event["stale_generations"], len(changed))

    position, fitness = stagnation_dung_beetle_optimize(
        objective, len(space), population=cli.population, iterations=cli.iterations,
        seed=experiment.SEED, initial_positions=positions,
        stagnation_patience=cli.perturb_patience, min_delta=cli.perturb_min_delta,
        local_proposal=lambda best, rng, scale: local_proposal(best, rng, scale, space),
        on_generation=on_generation)
    assert len(records) == budget
    params = decode_parameters(position, space)
    experiment.save_json(selected, {
        "parameters": params, "validation_rmse": float(fitness), "objective_calls": len(records),
        "distinct_parameters": len({json.dumps({key: row[key] for key in params}, sort_keys=True)
                                    for row in records}),
        "cached_calls": sum(row["cached"] for row in records),
        "perturbation_triggers": len(perturbations) // 2,
    })
    experiment.save_json(folder / "search_complete.json", {"complete": True})
    return params


def draw_results(folder, dataset, predictions):
    fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
    ax.plot(predictions.cycle, predictions.SOH_true, color="black", lw=1.5, label="Measured SOH")
    ax.plot(predictions.cycle, predictions.SOH_pred, color="#248e75", lw=1.2, label="Predicted SOH")
    ax.set(title=dataset, xlabel="Cycle", ylabel="SOH")
    ax.legend(frameon=False)
    ax.grid(alpha=.15)
    fig.savefig(folder / "test_predictions.png", dpi=300)
    plt.close(fig)
    history = pd.read_csv(folder / "search_history.csv")
    events = experiment.read_json(folder / "perturbation_events.json")["events"]
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    ax.plot(history.evaluation, history.best_validation_rmse, color="#2878b5", lw=1.5)
    for index, generation in enumerate(sorted({event["generation"] for event in events})):
        x = int(history.loc[history.generation.eq(generation), "evaluation"].min())
        ax.axvline(x, color="#bd5b4b", alpha=.6, ls="--", lw=.9,
                   label="Recovery candidates enter search" if index == 0 else None)
    ax.set(title=dataset, xlabel="Candidate evaluations", ylabel="Best validation RMSE")
    if events:
        ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=.15)
    fig.savefig(folder / "search_convergence.png", dpi=300)
    plt.close(fig)


def run_dataset(prepared, space, training, cli, device, output):
    folder = output / prepared.dataset
    folder.mkdir(exist_ok=True)
    if (folder / "completion.json").exists():
        LOG.info("Skip completed %s", prepared.dataset)
        return experiment.read_json(folder / "metrics.json")
    experiment.save_json(folder / "data_provenance.json", prepared.data)
    params = search(prepared, space, training, cli, device, folder)
    if not (folder / "fit_complete.json").exists():
        experiment.atomic_json(folder / "progress.json", {"dataset": prepared.dataset, "stage": "final_refit"})
        LOG.info("%s final refit START", prepared.dataset)
        fitted = experiment.fit_pipeline(prepared, params, training, cli, device, final=True)
        experiment.save_final(folder, fitted, prepared, ARM)
        del fitted
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    row, table = experiment.evaluate_arm(prepared, folder, ARM, device)
    pd.DataFrame([row]).to_csv(folder / "metrics.csv", index=False, encoding="utf-8-sig")
    draw_results(folder, prepared.dataset, table)
    experiment.atomic_json(folder / "progress.json", {"dataset": prepared.dataset, "stage": "complete"})
    experiment.save_json(folder / "completion.json", {"dataset": prepared.dataset, "complete": True,
                         "heldout_test_scored_after_selection": True})
    return row


def source_paths(prepared):
    paths = {Path(__file__).resolve(), Path(experiment.__file__).resolve(),
             ROOT / "src/legacy_stagnation_optimizer.py", ROOT / "src/dung_beetle_optimizer.py",
             experiment.REFERENCE / "run_config.json"}
    for module in list(sys.modules.values()) + [item.module for item in prepared.values()]:
        filename = getattr(module, "__file__", None)
        if filename:
            path = Path(filename).resolve()
            if path.suffix == ".py" and ROOT in path.parents:
                relative = path.relative_to(ROOT)
                if not relative.parts[0].startswith(".venv"):
                    paths.add(path)
    return sorted(paths)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=experiment.DATASETS, default=list(experiment.DATASETS))
    parser.add_argument("--population", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=12)
    parser.add_argument("--perturb-patience", type=int, default=3)
    parser.add_argument("--perturb-min-delta", type=float, default=0.0)
    parser.add_argument("--search-epochs", type=int, default=30)
    parser.add_argument("--search-patience", type=int, default=6)
    parser.add_argument("--final-epochs", type=int, default=100)
    parser.add_argument("--final-patience", type=int, default=15)
    parser.add_argument("--device", choices=("cpu", "auto", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, help="Optional PyTorch intra-op threads; default keeps this environment's setting")
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--run-dir", type=Path, help="Resume by deterministic replay using the saved candidate cache")
    parser.add_argument("--check-only", action="store_true", help="Check data, shapes and causal inputs; do not train")
    cli = parser.parse_args()
    if len(set(cli.datasets)) != len(cli.datasets):
        parser.error("Duplicate datasets")
    if cli.population < 8 or min(cli.iterations, cli.perturb_patience, cli.search_epochs,
                                 cli.search_patience, cli.final_epochs, cli.final_patience) < 1:
        parser.error("Population >= 8; generations, epochs and patience must be positive")
    if not np.isfinite(cli.perturb_min_delta) or cli.perturb_min_delta < 0:
        parser.error("perturb-min-delta must be finite and nonnegative")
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
    prepared = {dataset: experiment.prepare(dataset) for dataset in cli.datasets}
    space = make_search_space(next(iter(prepared.values())).module, continuous_mlp_dropout=True,
                              separate_mlp_learning_rate=True, mlp_dropout_min=.01)
    assert len(space) == 13
    training = experiment.read_json(experiment.REFERENCE / "run_config.json")["arguments"]
    if cli.check_only:
        for dataset, item in prepared.items():
            positions = chaotic_population(experiment.SEED, cli.population, len(space))
            rng = np.random.default_rng(experiment.SEED)
            for position in positions:
                for candidate in (position, local_proposal(position, rng, .15, space)[0]):
                    params = decode_parameters(candidate, space)
                    assert params["ia_layers"] == params["ca_layers"] == 1
                    assert params["d_model"] % params["n_heads"] == 0
                    assert .01 <= params["mlp_dropout"] <= .3
            params = decode_parameters(positions[0], space)
            args = SimpleNamespace(**{**training, **params, "seed": experiment.SEED})
            config = item.adapter.config_for(args, experiment.HORIZON, "TimeBridge-Original")
            config.attn_dropout = args.attn_dropout
            experiment.seed_all(experiment.SEED)
            base = item.module.build_plain_timebridge(config).to(device).eval()
            corrector = experiment.residual.make_model(8, args, True, device).eval()
            window = item.values[:experiment.HISTORY][None]
            blocks = np.zeros((len(item.values) - item.bounds[1] - experiment.HORIZON + 1,
                               experiment.HORIZON), np.float32)
            context = experiment.residual.ObservedResidualContext(blocks, item.bounds[1])
            appended = context(window, np.array([item.bounds[1]]))
            with torch.inference_mode():
                forecast = base(torch.from_numpy(window).to(device), None, None, None)[..., -1]
                correction = corrector(torch.from_numpy(appended).to(device), forecast)
            assert correction.shape == (1, experiment.HORIZON) and corrector.net[0].in_features == 97
            assert torch.isfinite(correction).all()
            print(f"{dataset}: rows={len(item.frame)}; 13D; L64/H8; MLP inputs=97; data/shapes/causality OK")
        print(f"No training performed. Budget per battery: {cli.population * cli.iterations} evaluations.")
        return
    paths = source_paths(prepared)
    settings = {
        "datasets": cli.datasets, "model": MODEL, "ablation": False,
        "features": experiment.FEATURES, "SOH_in_input": True,
        "history": 64, "horizon": 8, "seed": experiment.SEED, "residual_count": 8,
        "residual_module": "Original MLP inputs + eight observed TimeBridge errors + valid-length flag",
        "split": [.5, .1, .1, .1, .2], "population": cli.population, "iterations": cli.iterations,
        "evaluations_per_dataset": cli.population * cli.iterations,
        "search_dimensions": len(space), "search_space": space,
        "chaotic_initialization": "Logistic r=4, 100 burn-in; all individuals generated",
        "first_candidate_injected": False, "perturb_patience": cli.perturb_patience,
        "perturb_min_delta": cli.perturb_min_delta,
        "perturbation": "Two poor proposals: sparse local mutation of best-ever + uniform restart",
        "local_coordinates": [2, 4], "local_scale": "0.03 + 0.17*(1-generation/iterations)",
        "keep_historical_best": True, "explicit_population_elite_copy": False,
        "optimizer_early_stop": False, "model_training_early_stop": True,
        "search_epochs": cli.search_epochs, "search_patience": cli.search_patience,
        "final_epochs": cli.final_epochs, "final_patience": cli.final_patience,
        "fitness": "Full model validation RMSE on 70-80%; test never used for selection",
        "training_args": training, "data": {name: item.data for name, item in prepared.items()},
        "device": str(device), "torch_version": str(torch.__version__),
        "torch_threads": torch.get_num_threads(), "logical_cpus": os.cpu_count(),
        "source_sha256": {str(path.relative_to(ROOT)): experiment.hash_file(path) for path in paths},
    }
    output = (cli.run_dir or cli.output_root / datetime.now().strftime("%Y%m%d_%H%M%S_%f")).resolve()
    output.mkdir(parents=True, exist_ok=cli.run_dir is not None)
    settings_path = output / "experiment_settings.json"
    if settings_path.exists() and experiment.read_json(settings_path) != settings:
        raise ValueError("Saved settings/data/source differ; choose a new run directory")
    if not settings_path.exists():
        experiment.save_json(settings_path, settings)
        manifest = {}
        for path in paths:
            # Keep snapshot paths short enough for Windows installations
            # without long-path support, including archived model sources.
            destination = output / "source_code" / f"{experiment.hash_file(path)[:10]}_{path.name}"
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
            manifest[str(path.relative_to(ROOT))] = destination.name
        experiment.save_json(output / "source_code/manifest.json", manifest)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", handlers=[
        logging.StreamHandler(), logging.FileHandler(output / "run.log", encoding="utf-8")])
    LOG.info("Output: %s | device=%s | torch_threads=%d | logical_CPUs=%s",
             output, device, torch.get_num_threads(), os.cpu_count())
    rows = []
    for item in prepared.values():
        rows.append(run_dataset(item, space, training, cli, device, output))
        pd.DataFrame(rows).to_csv(output / "all_dataset_metrics.csv", index=False, encoding="utf-8-sig")
    experiment.save_json(output / "completion.json", {"complete": True, "datasets": cli.datasets, "model": MODEL})
    LOG.info("COMPLETED: %s", output)


if __name__ == "__main__":
    main()
