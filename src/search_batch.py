"""Independently tune CS2_35/37/38: standard vs chaotic multi-elite DBO.

Reuse the exact CS2_36 training/search implementations. Default 8x12 calls
per method, seed 2004, continuous MLP dropout [0, 0.4], L64/H8, 13 dimensions.
Datasets run sequentially, with separate candidate caches and model weights.
"""

from __future__ import annotations

import argparse
from datetime import datetime
import gc
import logging
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import search_engine as engine

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

experiment = engine.experiment
DATASETS = ("CS2_35", "CS2_37", "CS2_38")
OUTPUT_ROOT = ROOT / "results/CS2_other_standard_multi_elite_dropout0_04_8x12"
CS36_RESULT = ROOT / "results/CS2_36_standard_multi_elite_dropout0_04_8x12/20261219_131548_402240"
LOG = logging.getLogger("other_cs2_standard_multi_elite")


def check_input(prepared, space, training, cli, device):
    initial = engine.chaotic_population(experiment.SEED, cli.population, len(space))
    for position in initial:
        params = engine.decode_parameters(position, space)
        assert params["ia_layers"] == params["ca_layers"] == 1
        assert params["d_model"] % params["n_heads"] == 0
        assert 0 <= params["mlp_dropout"] <= .4
    index = list(space).index("mlp_dropout")
    for coordinate in (0., 1.):
        position = initial[0].copy()
        position[index] = coordinate
        assert engine.decode_parameters(position, space)["mlp_dropout"] == coordinate * .4
    args = SimpleNamespace(**{**training, **engine.decode_parameters(initial[0], space), "seed": experiment.SEED})
    config = prepared.adapter.config_for(args, 8, "TimeBridge-Original")
    config.attn_dropout = args.attn_dropout
    experiment.seed_all(experiment.SEED)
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
    print(f"{prepared.dataset}: rows={len(prepared.frame)}; methods={','.join(engine.METHODS)}; "
          f"{cli.population}x{cli.iterations}={cli.population*cli.iterations} evaluations/method; "
          "13D; MLP Dropout [0,0.4]; L64/H8; inputs=97; data/shapes/causality OK", flush=True)


def run_dataset(prepared, space, training, cli, device, output):
    engine.DATASET = prepared.dataset
    folder = output / prepared.dataset
    folder.mkdir(exist_ok=True)
    if (folder / "completion.json").exists():
        LOG.info("Skip completed %s", prepared.dataset)
        return pd.read_csv(folder / "metrics.csv").to_dict("records")
    experiment.save_json(folder / "data_provenance.json", prepared.data)
    cache_path = folder / "candidate_cache.json"
    cache = experiment.read_json(cache_path) if cache_path.exists() else {}
    for algorithm, config in engine.METHODS.items():
        params = engine.search(prepared, space, training, cli, device, output, algorithm, cache)
        destination = folder / config["name"]
        if not (destination / "fit_complete.json").exists():
            experiment.atomic_json(output / "progress.json", {
                "dataset": prepared.dataset, "algorithm": algorithm, "stage": "final_refit"})
            LOG.info("%s %s final refit START", prepared.dataset, algorithm)
            fitted = experiment.fit_pipeline(prepared, params, training, cli, device, final=True)
            experiment.save_final(destination, fitted, prepared, config["arm"])
            del fitted
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    # Selection/refitting of both methods precedes any test scoring for this cell.
    rows, tables = [], {}
    for algorithm, config in engine.METHODS.items():
        destination = folder / config["name"]
        experiment.atomic_json(output / "progress.json", {
            "dataset": prepared.dataset, "algorithm": algorithm, "stage": "test_evaluation"})
        row, table = experiment.evaluate_arm(prepared, destination, config["arm"], device)
        row = {**row, "algorithm": algorithm}
        rows.append(row)
        tables[algorithm] = table
        pd.DataFrame([row]).to_csv(destination / "metrics.csv", index=False, encoding="utf-8-sig")
        experiment.save_json(destination / "completion.json", {
            "complete": True, "dataset": prepared.dataset, "algorithm": algorithm})
    pd.DataFrame(rows).to_csv(folder / "metrics.csv", index=False, encoding="utf-8-sig")
    engine.plot_results(output, rows, tables)
    experiment.save_json(folder / "completion.json", {
        "complete": True, "dataset": prepared.dataset, "methods": list(engine.METHODS),
        "all_methods_selected_before_test": True})
    LOG.info("%s COMPLETE", prepared.dataset)
    return rows


def plot_summary(rows, output, filename):
    data = pd.DataFrame(rows)
    datasets = sorted(data.dataset.unique())
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    x = np.arange(len(datasets))
    for ax, metric in zip(axes.flat, ("RMSE", "MAE", "MAPE", "R2")):
        for index, (algorithm, config) in enumerate(engine.METHODS.items()):
            subset = data.loc[data.algorithm.eq(algorithm)].set_index("dataset")
            values = subset.loc[datasets, metric].to_numpy()
            ax.bar(x + (index - (len(engine.METHODS) - 1) / 2) * .34, values, width=.32,
                   color=config["color"], label=config["label"])
        ax.set(title=metric, xticks=x, xticklabels=datasets)
        ax.grid(axis="y", alpha=.15)
        ax.set_axisbelow(True)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="outside upper center", ncol=2, frameon=False)
    fig.savefig(output / filename, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--methods", nargs="+", choices=("standard", "multi_elite"),
                        default=["standard", "multi_elite"])
    parser.add_argument("--d-model-choices", nargs="+", type=int,
                        help="Override the embedding-dimension candidates")
    parser.add_argument("--d-ff-choices", nargs="+", type=int,
                        help="Override the feed-forward-dimension candidates")
    parser.add_argument("--population", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=12)
    parser.add_argument("--elite-size", type=int, default=3)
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
    cli.perturb_patience = 3  # Unused by the two selected methods; common engine namespace.
    if len(set(cli.datasets)) != len(cli.datasets):
        parser.error("Duplicate datasets")
    if len(set(cli.methods)) != len(cli.methods):
        parser.error("Duplicate methods")
    for label, choices in (("d_model", cli.d_model_choices), ("d_ff", cli.d_ff_choices)):
        if choices is not None and (any(value <= 0 for value in choices)
                                    or len(set(choices)) != len(choices)):
            parser.error(f"{label} candidates must be distinct positive integers")
    if cli.d_model_choices and any(value % 8 for value in cli.d_model_choices):
        parser.error("d_model candidates must be divisible by the largest attention head count (8)")
    if cli.population < 4 or not 1 <= cli.elite_size <= cli.population or min(
        cli.iterations, cli.search_epochs, cli.search_patience, cli.final_epochs, cli.final_patience) < 1:
        parser.error("Population>=4, elite size<=population, and all training budgets positive")
    if cli.threads is not None:
        if cli.threads < 1:
            parser.error("threads must be positive")
        torch.set_num_threads(cli.threads)
    if cli.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if cli.device == "auto" else cli.device)
    engine.METHODS = {name: engine.METHODS[name] for name in cli.methods}
    experiment.residual.MEMORY = 8
    experiment.residual.check_synthetic_context()
    experiment.residual.LOG.setLevel(logging.WARNING)
    prepared = {name: experiment.prepare(name) for name in cli.datasets}
    space = engine.make_space(next(iter(prepared.values())).module)
    assert all(engine.make_space(item.module) == space for item in prepared.values())
    if cli.d_model_choices is not None:
        space["d_model"] = sorted(cli.d_model_choices)
    if cli.d_ff_choices is not None:
        space["d_ff"] = sorted(cli.d_ff_choices)
    assert len(space) == 13
    training = experiment.read_json(experiment.REFERENCE / "run_config.json")["arguments"]
    if cli.check_only:
        print(f"Methods: {list(engine.METHODS)}; d_model={space['d_model']}; d_ff={space['d_ff']}")
        for item in prepared.values():
            check_input(item, space, training, cli, device)
        print("No training performed.")
        return
    paths = engine.source_paths(next(iter(prepared.values())))
    paths = sorted(set(paths) | {Path(__file__).resolve()} |
                   {Path(item.module.__file__).resolve() for item in prepared.values()})
    settings = {
        "datasets": cli.datasets, "methods": engine.METHODS, "features": experiment.FEATURES,
        "history": 64, "horizon": 8, "residual_count": 8, "SOH_in_input": True, "seed": experiment.SEED,
        "split": [.5, .1, .1, .1, .2], "population": cli.population, "iterations": cli.iterations,
        "evaluations_per_method_dataset": cli.population * cli.iterations,
        "total_evaluations": len(cli.datasets) * len(engine.METHODS) * cli.population * cli.iterations,
        "search_dimensions": len(space), "search_space": space, "mlp_dropout_fixed": False,
        "elite_size": cli.elite_size, "stagnation_perturbation": False, "random_restart": False,
        "standard_initialization": "Uniform random", "multi_elite_initialization": "Logistic r=4, 100 burn-in",
        "elite_selection": "Historical decoded-parameter distinct archive; descending linear rank weights",
        "initial_candidate_injected": False, "cross_dataset_parameter_transfer": False,
        "shared_candidate_cache": "Within each dataset only",
        "fitness": "Full model validation RMSE on 70-80%; all selected methods chosen before test per dataset",
        "search_epochs": cli.search_epochs, "search_patience": cli.search_patience,
        "final_epochs": cli.final_epochs, "final_patience": cli.final_patience,
        "optimizer_early_stop": False, "model_training_early_stop": True,
        "training_args": training, "data": {name: item.data for name, item in prepared.items()},
        "device": str(device), "torch_threads": torch.get_num_threads(),
        "torch_version": str(torch.__version__), "logical_cpus": os.cpu_count(),
        "source_sha256": {str(path.relative_to(ROOT)): experiment.hash_file(path) for path in paths},
    }
    output = (cli.run_dir or cli.output_root / datetime.now().strftime("%Y%m%d_%H%M%S_%f")).resolve()
    output.mkdir(parents=True, exist_ok=cli.run_dir is not None)
    settings_path = output / "experiment_settings.json"
    if settings_path.exists():
        if experiment.read_json(settings_path) != settings:
            raise ValueError("Saved data/source/settings differ; choose a new directory")
    else:
        experiment.save_json(settings_path, settings)
        manifest = {}
        for path in paths:
            destination = output / "source_code" / f"{experiment.hash_file(path)[:10]}_{path.name}"
            destination.parent.mkdir(exist_ok=True)
            shutil.copy2(path, destination)
            manifest[str(path.relative_to(ROOT))] = destination.name
        experiment.save_json(output / "source_code/manifest.json", manifest)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", handlers=[
        logging.StreamHandler(), logging.FileHandler(output / "run.log", encoding="utf-8")])
    LOG.info("Output: %s | datasets=%s | %dx%d per method/dataset | device=%s threads=%d",
             output, cli.datasets, cli.population, cli.iterations, device, torch.get_num_threads())
    rows = []
    for item in prepared.values():
        rows.extend(run_dataset(item, space, training, cli, device, output))
        pd.DataFrame(rows).to_csv(output / "all_dataset_metrics.csv", index=False, encoding="utf-8-sig")
        plot_summary(rows, output, "performance_comparison.png")
    # Reuse the completed CS2_36 test scores only for the final presentation.
    # They never enter initialization, candidate selection, training or caches.
    if (CS36_RESULT / "completion.json").exists():
        archived_settings = experiment.read_json(CS36_RESULT / "experiment_settings.json")
        keys = ("features", "history", "horizon", "residual_count", "SOH_in_input", "seed", "split",
                "population", "iterations", "search_dimensions", "search_space", "elite_size",
                "search_epochs", "search_patience", "final_epochs", "final_patience", "training_args")
        if all(archived_settings[key] == settings[key] for key in keys):
            archived = pd.read_csv(CS36_RESULT / "metrics.csv")
            combined = pd.concat([pd.DataFrame(rows), archived], ignore_index=True).sort_values(["dataset", "algorithm"])
            combined.to_csv(output / "all_four_dataset_metrics.csv", index=False, encoding="utf-8-sig")
            plot_summary(combined.to_dict("records"), output, "all_four_dataset_performance.png")
            experiment.save_json(output / "CS2_36_result_source.json", {
                "reused_metrics": str(CS36_RESULT / "metrics.csv"), "training_repeated": False})
    experiment.atomic_json(output / "progress.json", {"stage": "complete", "datasets": cli.datasets})
    experiment.save_json(output / "completion.json", {"complete": True, "datasets": cli.datasets,
                         "methods": list(engine.METHODS), "all_methods_selected_before_test_per_dataset": True})
    LOG.info("COMPLETED: %s", output)


if __name__ == "__main__":
    main()
