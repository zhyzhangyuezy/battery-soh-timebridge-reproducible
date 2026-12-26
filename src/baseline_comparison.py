"""Twenty baselines with fixed adapted parameters, seven HIs, L64/H8.

No hyperparameter optimization. Train each model once per battery, with
validation-based neural early stopping. Matches the proposed method's data,
first-50%-fitted scaler, held-out last 20% and non-overlapping H8 test origins.
"""
from __future__ import annotations

import argparse
import gc
import logging
import os
from pathlib import Path
import shutil
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import benchmark_shared as shared
import baseline_models as models
import numpy as np
import pandas as pd
import torch

LOG = logging.getLogger("twenty_fixed")
OUTPUT_ROOT = ROOT / "results/CS2_twenty_fixed_sevenHI_L64_H8_seed2004"


def adapted_parameters(name):
    if name == "Ridge":
        return {"alpha": 1.0}
    if name == "SVR":
        return {"C": 1.0, "epsilon": .1, "gamma": "scale"}
    if name in ("RandomForest", "ExtraTrees"):
        return {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 2, "max_features": .7}
    if name == "XGBoost":
        return {"n_estimators": 300, "max_depth": 3, "learning_rate": .03,
                "subsample": .8, "colsample_bytree": .8, "reg_lambda": 1., "min_child_weight": 1}
    training = {"learning_rate": .001, "batch_size": 32}
    if name in ("LSTM", "BiLSTM", "GRU", "TCN"):
        return {**training, "hidden": 64, "layers": 2, "dropout": .1}
    if name == "DLinear":
        return {**training, "moving_avg": 9, "individual": False}
    if name == "FreTS":
        return {**training, "channel_independence": "0"}
    if name == "SegRNN":
        return {**training, "d_model": 64, "dropout": .1, "seg_len": 8}
    architecture = {**training, "d_model": 64, "e_layers": 2, "dropout": .1}
    if name in ("Transformer", "PatchTST", "iTransformer", "TimeXer"):
        architecture.update(n_heads=4, d_ff=128)
    if name in ("PatchTST", "TimeXer"):
        architecture["patch_len"] = 8
    if name == "TiDE":
        architecture.update(d_ff=128, d_layers=1)
    if name == "TimesNet":
        architecture.update(d_ff=128, top_k=3)
    if name == "TimeMixer":
        architecture.update(d_ff=128, down_sampling_layers=2, moving_avg=9)
    if name not in models.MODELS:
        raise ValueError(name)
    return architecture


def run_one(name, prepared, cli, device, output):
    folder = output / prepared.dataset / name
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "completion.json").exists():
        LOG.info("Skip completed %s %s", prepared.dataset, name)
        return shared.read_json(folder / "metrics.json")
    params = adapted_parameters(name)
    shared.write_json(folder / "fixed_parameters.json", {
        "parameters": params, "hyperparameter_search": False, "source": "Fixed benchmark adaptation"})
    status = {"dataset": prepared.dataset, "model": name, "stage": "training",
              "hyperparameter_search": False}
    shared.write_json(output / "progress.json", status)
    LOG.info("%s %s training START (fixed parameters)", prepared.dataset, name)
    started = perf_counter()
    model, val_rmse, epoch, history = shared.fit(name, params, prepared, cli, device, final=True,
        progress=lambda epoch, maximum: shared.write_json(output / "progress.json",
            {**status, "training_epoch": epoch, "max_training_epochs": maximum}))
    if name in models.TABULAR:
        shared.joblib.dump(model, folder / "model.joblib")
    else:
        torch.save({"state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
            "model": name, "parameters": params, "history": 64, "horizon": 8, "input_channels": 8,
            "preprocessing": prepared.preprocessing, "best_epoch": epoch}, folder / "model.pt")
        pd.DataFrame(history).to_csv(folder / "training_history.csv", index=False)
    shared.write_json(folder / "model_config.json", {"model": name, "parameters": params,
        "input_channels": 8, "hyperparameter_search": False, "best_epoch": epoch,
        "validation_RMSE": val_rmse, "backbone_config": getattr(model, "config", None),
        "target": "absolute SOH; direct H8", "architecture": str(model)})
    shared.write_json(output / "progress.json", {**status, "stage": "test_evaluation"})
    predictions = shared.test_predictions(name, model, params, prepared, device)
    reference = pd.read_csv(shared.reference_folder(prepared.dataset) / "test_predictions.csv")
    for column in ("cycle", "forecast_origin_row", "last_observed_cycle", "horizon_step"):
        np.testing.assert_array_equal(predictions[column], reference[column])
    np.testing.assert_allclose(predictions.SOH_true, reference.SOH_true, rtol=0, atol=1e-12)
    row = {"dataset": prepared.dataset, "model": name, "seed": cli.seed,
        "group": "classic" if name in models.CLASSIC else "recent", "history": 64, "horizon": 8,
        "train_rows": prepared.train_end, "validation_rows": prepared.test_start - prepared.train_end,
        "test_points": len(predictions), "hyperparameter_search": False,
        "best_epoch": epoch, "validation_RMSE": val_rmse, "elapsed_seconds": perf_counter() - started,
        **shared.scores(predictions.SOH_true, predictions.SOH_pred)}
    predictions.to_csv(folder / "test_predictions.csv", index=False, encoding="utf-8-sig")
    shared.plot_prediction(predictions, prepared.dataset, name, folder)
    shared.write_json(folder / "metrics.json", row)
    shared.write_json(folder / "completion.json", {"complete": True, "model": name, "dataset": prepared.dataset})
    LOG.info("%s %s COMPLETE | TEST RMSE=%.8f MAE=%.8f", prepared.dataset, name, row["RMSE"], row["MAE"])
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=shared.DATASETS, default=list(shared.DATASETS))
    parser.add_argument("--models", nargs="+", choices=models.MODELS, default=list(models.MODELS))
    parser.add_argument("--seed", type=int, default=2004)
    parser.add_argument("--epochs", dest="final_epochs", type=int, default=100)
    parser.add_argument("--patience", dest="final_patience", type=int, default=15)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--tree-threads", type=int)
    parser.add_argument("--device", choices=("cpu", "auto", "cuda"), default="cpu")
    parser.add_argument("--run-dir", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--check-only", action="store_true")
    cli = parser.parse_args()
    if (len(set(cli.datasets)) != len(cli.datasets) or len(set(cli.models)) != len(cli.models)
            or min(cli.final_epochs, cli.final_patience) < 1):
        parser.error("Invalid or duplicate settings")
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
    manifest = shared.check_sources()
    prepared = {name: shared.prepare(name) for name in cli.datasets}
    if cli.check_only:
        logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
        for item in prepared.values():
            print(f"CHECK {item.dataset}: train={item.train_end}; validation={item.test_start-item.train_end}; "
                  f"test={len(item.frame)-item.test_start}; scaler_rows={item.scale_end}; inputs=8 OK", flush=True)
        for name in cli.models:
            params = adapted_parameters(name)
            shared.seed_all(cli.seed, torch)
            if name in models.TABULAR:
                model = models.build_tabular(name, params, cli.seed, cli.tree_threads)
                assert model is not None
            else:
                model = models.build_network(name, params).to(device)
                model.eval()
                with torch.inference_mode():
                    prediction = model(torch.randn(2, 64, 8, device=device))
                assert prediction.shape == (2, 8) and torch.isfinite(prediction).all(), name
            print(f"CHECK {name}: fixed adapted parameters OK", flush=True)
            del model
            gc.collect()
        print("CHECKS PASSED. No model fitting or hyperparameter search performed.")
        return
    paths = [Path(__file__).resolve(), Path(shared.__file__).resolve(), Path(models.__file__).resolve(),
        ROOT / "src/forecast_adapter.py", ROOT / "src/benchmark_protocol.py",
        ROOT / "src/legacy_elite_optimizer.py"]
    config = {"datasets": cli.datasets, "models": cli.models, "features": shared.FEATURES,
        "input_channels": 8, "SOH_in_input": True, "history": 64, "horizon": 8, "seed": cli.seed,
        "target": "absolute SOH; direct multi-step", "test_update_interval": 8,
        "split": [.7, .1, .2], "preprocessing_fit_fraction": .5, "hyperparameter_search": False,
        "residual_MLP": False, "historical_error_input": False, "cross_battery_transfer": False,
        "fixed_parameters": {name: adapted_parameters(name) for name in cli.models},
        "max_neural_epochs": cli.final_epochs, "neural_patience": cli.final_patience,
        "neural_optimizer": "AdamW", "neural_loss": "MSE", "weight_decay": 1e-4,
        "data": {name: item.data for name, item in prepared.items()},
        "source_sha256": {str(path.relative_to(ROOT)): shared.file_hash(path) for path in paths},
        "model_source_commit": manifest["commit"], "model_source_sha256": manifest["sha256"],
        "device": str(device), "torch_threads": torch.get_num_threads(), "tree_threads": cli.tree_threads,
        "torch_version": str(torch.__version__)}
    output = cli.run_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "experiment_settings.json").exists():
        if shared.read_json(output / "experiment_settings.json") != config:
            parser.error("Existing settings/source/data differ; use a new --run-dir")
    else:
        shared.write_json(output / "experiment_settings.json", config)
        for path in paths:
            destination = output / "source_code" / path.name
            destination.parent.mkdir(exist_ok=True)
            shutil.copy2(path, destination)
        shared.write_json(output / "environment.json", {"python": sys.version, "logical_cpus": os.cpu_count(),
            "packages": {package: shared.importlib.metadata.version(package) for package in
                ("torch", "numpy", "pandas", "scipy", "scikit-learn", "xgboost", "joblib", "matplotlib")}})
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s", handlers=[
        logging.StreamHandler(sys.stdout), logging.FileHandler(output / "run.log", encoding="utf-8")])
    LOG.info("Output: %s | fixed parameters; NO SEARCH | models=%d datasets=%d | device=%s threads=%d",
             output, len(cli.models), len(cli.datasets), device, torch.get_num_threads())
    rows, failures = [], []
    for item in prepared.values():
        shared.write_json(output / item.dataset / "preprocessing.json", {**item.preprocessing,
            "fitted_rows": item.scale_end, "train_end": item.train_end, "test_start": item.test_start})
        for name in cli.models:
            try:
                rows.append(run_one(name, item, cli, device, output))
            except Exception as exc:
                LOG.exception("FAILED %s %s", item.dataset, name)
                failures.append({"dataset": item.dataset, "model": name, "error": repr(exc)})
                shared.write_json(output / "failures.json", {"failures": failures})
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            if rows:
                pd.DataFrame(rows).to_csv(output / "all_dataset_metrics.csv", index=False, encoding="utf-8-sig")
        if rows:
            shared.report(rows, output, cli.seed)
    complete = not failures and len(rows) == len(cli.models) * len(cli.datasets)
    shared.write_json(output / "completion.json", {"complete": complete, "completed_models": len(rows),
        "expected_models": len(cli.models) * len(cli.datasets), "failures": failures, "hyperparameter_search": False})
    shared.write_json(output / "progress.json", {"stage": "complete" if complete else "finished_with_failures",
        "completed_models": len(rows), "failed_models": len(failures)})
    LOG.info("FINISHED completed=%d failed=%d | %s", len(rows), len(failures), output)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
