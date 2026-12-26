"""Train ten established baselines and ten newer forecasting models on CS2 cells.

All models receive the same observed 64-row history (HI1..HI10 and SOH),
forecast eight SOH rows directly, and use a chronological 70/10/20 split.
Test origins advance by eight rows; observed history is refreshed only between
blocks. Newer models use pinned Time-Series-Library sources plus an explicitly
documented single-target readout. No hyperparameter search is performed.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import random
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLASSIC = ("Ridge", "SVR", "RandomForest", "ExtraTrees", "XGBoost",
           "LSTM", "BiLSTM", "GRU", "TCN", "Transformer")
RECENT = ("DLinear", "PatchTST", "iTransformer", "TiDE", "TimesNet",
          "TSMixer", "TimeMixer", "TimeXer", "FreTS", "SegRNN")
DATASETS = ("CS2_35", "CS2_36", "CS2_37", "CS2_38")
FEATURES = [f"HI{i}" for i in range(1, 11)]
SOURCE = {name: ROOT / "data" / f"{name}.csv" for name in DATASETS}

def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
                    encoding="utf-8")


def seed_all(seed, torch):
    random.seed(seed)
    import numpy as np
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def prepare_data(path, dataset, history, horizon, train_fraction=.7):
    import numpy as np
    import pandas as pd

    frame = pd.read_csv(path)
    missing = set(["cycle", "SOH", *FEATURES]) - set(frame.columns)
    if missing:
        raise ValueError(f"{dataset}: missing columns {sorted(missing)}")
    if dataset == "CS2_38":
        if int(frame.cycle.eq(1067).sum()) != 1:
            raise ValueError("CS2_38: expected exactly one excluded cycle 1067")
        frame = frame.loc[frame.cycle.ne(1067)].reset_index(drop=True)
    cycles = frame.cycle.to_numpy()
    if np.any(np.diff(cycles) <= 0) or not np.isfinite(frame.SOH).all():
        raise ValueError(f"{dataset}: cycles must increase and SOH must be measured")

    n = len(frame)
    train_end, val_end = int(n * train_fraction), int(n * .8)
    if train_end < history + horizon or val_end - train_end < horizon or n - val_end < horizon:
        raise ValueError(f"{dataset}: insufficient rows for L{history}/H{horizon}")
    columns = [*FEATURES, "SOH"]
    data = frame[columns].replace([np.inf, -np.inf], np.nan)
    training = data.iloc[:train_end]
    if training.isna().all().any():
        raise ValueError(f"{dataset}: a training feature is completely missing")
    fill = training.median()
    filled = data.ffill().fillna(fill)
    mean = filled.iloc[:train_end].mean().to_numpy(float)
    std = filled.iloc[:train_end].std(ddof=0).to_numpy(float)
    std[std < 1e-8] = 1.0
    values = ((filled.to_numpy(float) - mean) / std).astype(np.float32)
    preprocessing = {"columns": columns, "fill": fill.tolist(), "mean": mean.tolist(),
                     "std": std.tolist(), "fitted_rows": train_end,
                     "missing_values": "forward fill; training medians for leading gaps"}
    frame.attrs["preprocessing"] = preprocessing
    train_origins = np.arange(history, train_end - horizon + 1)
    val_origins = np.arange(train_end, val_end - horizon + 1)
    test_origins = np.arange(val_end, n, horizon)
    def windows(origins):
        return (np.stack([values[o-history:o] for o in origins]),
                np.stack([values[o:o+horizon, -1] for o in origins]))
    train, validation = windows(train_origins), windows(val_origins)
    return frame, values, train, validation, test_origins, train_end, val_end, mean, std


def direct_torch_model(name, history, horizon, channels, torch):
    from torch import nn
    import sys
    sys.path.insert(0, str(ROOT))
    if name in RECENT:
        from forecast_adapter import build_recent
        return build_recent(name, history, horizon, channels)
    from legacy_rolling_models import SequenceRegressor

    if name == "GRU":
        class DirectGRU(nn.Module):
            def __init__(self):
                super().__init__()
                self.rnn = nn.GRU(channels, 64, num_layers=2, dropout=.1,
                                  batch_first=True)
                self.head = nn.Linear(64, horizon)

            def forward(self, x):
                _, hidden = self.rnn(x)
                return self.head(hidden[-1])
        return DirectGRU()
    model = SequenceRegressor(name, history)
    model.head[-1] = nn.Linear(model.head[-1].in_features, horizon)
    return model


def fit_classic(name, train, validation, cli, device, folder, torch):
    import numpy as np
    import pandas as pd
    import joblib
    from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
    from sklearn.linear_model import Ridge
    from sklearn.multioutput import MultiOutputRegressor
    from sklearn.svm import SVR
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    x, y = train
    if name in CLASSIC[:5]:
        flat = x.reshape(len(x), -1)
        if name == "Ridge":
            model = Ridge(alpha=1.0, solver="svd")
        elif name == "SVR":
            model = MultiOutputRegressor(SVR(C=1.0, epsilon=.1, kernel="rbf"), n_jobs=2)
        elif name == "RandomForest":
            model = RandomForestRegressor(n_estimators=300, max_features=.7,
                                           min_samples_leaf=2, n_jobs=2,
                                           random_state=cli.seed)
        elif name == "ExtraTrees":
            model = ExtraTreesRegressor(n_estimators=300, max_features=.7,
                                         min_samples_leaf=2, n_jobs=2,
                                         random_state=cli.seed)
        else:
            from xgboost import XGBRegressor
            model = MultiOutputRegressor(XGBRegressor(
                n_estimators=300, max_depth=3, learning_rate=.03,
                subsample=.8, colsample_bytree=.8, objective="reg:squarederror",
                tree_method="hist", n_jobs=2, random_state=cli.seed), n_jobs=1)
        # Windows process workers cannot register non-ASCII temporary paths in
        # some joblib/loky versions. Use threads for both fitting and prediction.
        with joblib.parallel_backend("threading"):
            model.fit(flat, y)
        save_json(folder / "model_config.json", {key: value if isinstance(
            value, (str, int, float, bool, list, type(None))) else str(value)
            for key, value in model.get_params(deep=False).items()})
        joblib.dump(model, folder / "model.joblib")
        def predict_classic(input_x):
            with joblib.parallel_backend("threading"):
                return np.asarray(model.predict(input_x.reshape(len(input_x), -1)))

        return predict_classic

    seed_all(cli.seed, torch)
    model = direct_torch_model(name, cli.history, cli.horizon, x.shape[-1], torch).to(device)
    save_json(folder / "model_config.json", {
        "name": name, "parameters": sum(p.numel() for p in model.parameters()),
        "architecture": str(model), "backbone_config": getattr(model, "config", None),
        "optimizer": "AdamW", "loss": "MSE", "learning_rate": cli.learning_rate,
        "batch_size": cli.batch_size, "weight_decay": 1e-4,
        "max_epochs": cli.epochs, "patience": cli.patience})
    generator = torch.Generator().manual_seed(cli.seed)
    loader = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)),
                        batch_size=cli.batch_size, shuffle=True, generator=generator)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cli.learning_rate,
                                  weight_decay=1e-4)
    val_x = torch.from_numpy(validation[0])
    val_y = validation[1]
    best_loss, best_state, stale, best_epoch = math.inf, None, 0, 0
    history_records = []
    for epoch in range(1, cli.epochs + 1):
        model.train()
        train_sum = 0.
        for batch_x, batch_y in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(batch_x.to(device)), batch_y.to(device))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{name}: nonfinite training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_sum += float(loss.detach()) * len(batch_x)
        model.eval()
        with torch.no_grad():
            pred = np.concatenate([model(part.to(device)).cpu().numpy()
                                   for part in val_x.split(cli.batch_size)])
        val_loss = float(np.mean((pred - val_y) ** 2))
        history_records.append({"epoch": epoch, "train_mse_scaled": train_sum/len(x),
                                "validation_mse_scaled": val_loss})
        if np.isfinite(val_loss) and val_loss < best_loss:
            best_loss, best_epoch, stale = val_loss, epoch, 0
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
        else:
            stale += 1
        if epoch == 1 or epoch % 10 == 0 or stale >= cli.patience:
            print(f"  {name} epoch={epoch}/{cli.epochs} validation_MSE={val_loss:.6f} "
                  f"best_epoch={best_epoch}", flush=True)
        if stale >= cli.patience:
            break
    if best_state is None:
        raise FloatingPointError(f"{name}: no valid checkpoint")
    model.load_state_dict(best_state)
    pd.DataFrame(history_records).to_csv(folder / 'training_history.csv', index=False)
    torch.save({"state_dict": best_state, "best_epoch": best_epoch,
                "validation_mse_scaled": best_loss}, folder / "model.pt")

    def predict(input_x):
        model.eval()
        tensor = torch.from_numpy(input_x)
        with torch.no_grad():
            return np.concatenate([model(part.to(device)).cpu().numpy()
                                   for part in tensor.split(cli.batch_size)])
    return predict


def evaluate(name, predictor, frame, values, origins, mean, std, cli):
    import numpy as np
    import pandas as pd

    blocks = []
    for origin in origins:
        window = values[int(origin)-cli.history:int(origin)][None]
        block = np.asarray(predictor(window), dtype=float).reshape(-1)
        if len(block) != cli.horizon or not np.isfinite(block).all():
            raise ValueError(f"{name}: invalid forecast at row {origin}")
        blocks.extend(block[:min(cli.horizon, len(frame)-origin)])
    prediction = np.asarray(blocks) * std[-1] + mean[-1]
    start = int(origins[0])
    if len(prediction) != len(frame)-start:
        raise ValueError(f"{name}: missing or duplicate test predictions")
    return pd.DataFrame({"cycle": frame.cycle.iloc[start:].to_numpy(),
                         "SOH_true": frame.SOH.iloc[start:].to_numpy(float),
                         "SOH_pred": prediction,
                         "forecast_origin_row": np.repeat(origins, cli.horizon)[:len(prediction)],
                         "last_observed_cycle": np.repeat(
                             frame.cycle.to_numpy()[origins-1], cli.horizon)[:len(prediction)],
                         "horizon_step": np.arange(len(prediction)) % cli.horizon + 1})


def scores(truth, prediction):
    import numpy as np
    truth, prediction = np.asarray(truth), np.asarray(prediction)
    residual = prediction - truth
    denominator = float(np.sum((truth - truth.mean()) ** 2))
    return {"MAE": float(np.mean(np.abs(residual))),
            "RMSE": float(np.sqrt(np.mean(residual ** 2))),
            "MAPE": float(np.mean(np.abs(residual) / np.maximum(np.abs(truth), 1e-8))),
            "R2": float(1 - np.sum(residual ** 2) / denominator) if denominator > 0 else None}


def plot_metrics(rows, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    table = pd.DataFrame(rows)
    fig, axes = plt.subplots(2, 2, figsize=(13, 14), constrained_layout=True)
    for axis, (dataset, subset) in zip(axes.flat, table.groupby("dataset", sort=False)):
        subset = subset.sort_values("RMSE", ascending=True)
        colors = ["#2878a8" if group == "classic" else "#da7840"
                  for group in subset.group]
        axis.barh(subset.model, subset.RMSE, color=colors)
        axis.invert_yaxis()
        axis.set(title=dataset, xlabel="Test RMSE (SOH units)")
        axis.grid(axis="x", alpha=.2)
        axis.set_axisbelow(True)
    fig.savefig(output / "test_rmse_by_dataset.png", dpi=220)
    plt.close(fig)
    for dataset, subset in table.groupby("dataset", sort=False):
        fig, axes = plt.subplots(2, 2, figsize=(15, 15), constrained_layout=True)
        for axis, metric in zip(axes.flat, ("RMSE", "MAE", "MAPE", "R2")):
            axis.barh(subset.model, subset[metric], color="#2878a8")
            axis.invert_yaxis()
            axis.set(title=metric)
            axis.grid(axis="x", alpha=.2)
            axis.set_axisbelow(True)
        fig.suptitle(dataset)
        fig.savefig(output / dataset / "model_performance.png", dpi=220)
        plt.close(fig)
        subset.to_csv(output / dataset / "model_performance.csv", index=False,
                      encoding="utf-8-sig")


def plot_prediction(table, dataset, name, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axis = plt.subplots(figsize=(9, 4), constrained_layout=True)
    axis.plot(table.cycle, table.SOH_true, color="black", lw=1.3, label="Measured SOH")
    axis.plot(table.cycle, table.SOH_pred, color="#c7473b", lw=1.1, label=name)
    axis.set(title=dataset, xlabel="Cycle", ylabel="SOH")
    axis.legend(frameon=False)
    axis.grid(alpha=.15)
    fig.savefig(folder / "test_predictions.png", dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--models", nargs="+", choices=(*CLASSIC, *RECENT),
                        default=(*CLASSIC, *RECENT))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--history", type=int, default=64)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2004)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--train-fraction", type=float, default=.7,
                        help="Chronological training fraction; validation ends at 80%%")
    parser.add_argument("--check-only", action="store_true")
    cli = parser.parse_args()
    # JSON restores tuples as lists; keep persisted and in-memory settings equal.
    cli.datasets = list(cli.datasets)
    cli.models = list(cli.models)
    if (len(set(cli.models)) != len(cli.models) or len(set(cli.datasets)) != len(cli.datasets)
            or min(cli.history, cli.horizon, cli.epochs, cli.patience,
                   cli.batch_size) < 1 or not math.isfinite(cli.learning_rate)
            or cli.learning_rate <= 0 or not 0 < cli.train_fraction < .8):
        parser.error("Invalid or duplicated experiment settings")
    missing = [str(SOURCE[name]) for name in cli.datasets if not SOURCE[name].is_file()]
    if missing:
        parser.error(f"Missing health-factor files: {missing}")
    config = {"datasets": cli.datasets, "classic": [m for m in cli.models if m in CLASSIC],
              "recent": [m for m in cli.models if m in RECENT],
              "seed": cli.seed, "history": cli.history, "horizon": cli.horizon,
              "split": [cli.train_fraction, round(.8-cli.train_fraction, 10), 0.2],
              "features": [*FEATURES, "SOH"],
              "target": "absolute SOH; direct multi-step",
              "test_context": "observed history refreshed between nonoverlapping blocks",
              "early_stop": {"classic_neural_epochs": cli.patience,
                             "recent_neural_epochs": cli.patience},
              "epochs": cli.epochs,
              "batch_size": cli.batch_size, "learning_rate": cli.learning_rate,
              "device": cli.device, "sources": {key: str(SOURCE[key]) for key in cli.datasets},
              "source_sha256": {key: hashlib.sha256(SOURCE[key].read_bytes()).hexdigest()
                                for key in cli.datasets}}
    if cli.check_only:
        print(json.dumps(config, ensure_ascii=False, indent=2))
        return

    required = {"numpy": "numpy", "pandas": "pandas", "torch": "torch",
                "sklearn": "scikit-learn", "joblib": "joblib",
                "matplotlib": "matplotlib", "scipy": "scipy", "tqdm": "tqdm"}
    if "XGBoost" in cli.models:
        required["xgboost"] = "xgboost"
    missing_packages = [package for module, package in required.items()
                        if importlib.util.find_spec(module) is None]
    if missing_packages:
        parser.error("Missing dependencies: " + ", ".join(missing_packages) +
                     ". Install requirements_cs2_twenty_models.txt with this Python interpreter.")

    import numpy as np
    import pandas as pd
    import torch
    torch.set_num_threads(2)
    if cli.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    device = torch.device("cuda" if cli.device == "auto" and torch.cuda.is_available()
                          else "cpu" if cli.device == "auto" else cli.device)
    if any(name in RECENT for name in cli.models):
        from forecast_adapter import SOURCE_ROOT
        if not (SOURCE_ROOT / 'source_manifest.json').is_file():
            parser.error('Run scripts/prepare_twenty_model_sources.py first')
        manifest = json.loads((SOURCE_ROOT / 'source_manifest.json').read_text(encoding='utf-8'))
        for relative, expected in manifest['sha256'].items():
            if hashlib.sha256((SOURCE_ROOT / relative).read_bytes()).hexdigest() != expected:
                parser.error(f'Model source checksum mismatch: {relative}')
        config['model_source_commit'] = manifest['commit']

    output = cli.run_dir or (ROOT / f"results/CS2_twenty_model_benchmark_L{cli.history}_H{cli.horizon}" /
                             datetime.now().strftime("%Y%m%d_%H%M%S"))
    if output.exists() and (output / "experiment_config.json").is_file():
        old = json.loads((output / "experiment_config.json").read_text(encoding="utf-8"))
        if old != config:
            differences = [key for key in sorted(set(old) | set(config))
                           if old.get(key) != config.get(key)]
            raise ValueError("Existing run directory has different settings for: " +
                             ", ".join(differences) +
                             ". Use a new --run-dir for changed experiments.")
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / "experiment_config.json", config)
    save_json(output / "environment.json", {"torch": torch.__version__,
        "device": str(device), "python": __import__('sys').version,
        "packages": {name: importlib.metadata.version(name) for name in (
            "numpy", "pandas", "scikit-learn", "xgboost", "matplotlib")}})
    results = []
    for dataset in cli.datasets:
        prepared = prepare_data(SOURCE[dataset], dataset, cli.history, cli.horizon,
                                cli.train_fraction)
        frame, values, train, val, origins, train_end, val_end, mean, std = prepared
        dataset_folder = output / dataset
        dataset_folder.mkdir(parents=True, exist_ok=True)
        save_json(dataset_folder / 'preprocessing.json', frame.attrs['preprocessing'])
        for name in cli.models:
            folder = output / dataset / name
            folder.mkdir(parents=True, exist_ok=True)
            metrics_file = folder / "metrics.json"
            if metrics_file.is_file() and (folder / "test_predictions.csv").is_file():
                row = json.loads(metrics_file.read_text(encoding="utf-8"))
            else:
                started = time.monotonic()
                print(f"Training {dataset} {name}...", flush=True)
                predictor = fit_classic(name, train, val, cli, device, folder, torch)
                table = evaluate(name, predictor, frame, values, origins, mean, std, cli)
                row = {"dataset": dataset, "model": name,
                       "group": "classic" if name in CLASSIC else "recent",
                       "seed": cli.seed, "history": cli.history, "horizon": cli.horizon,
                       "train_rows": train_end, "validation_rows": val_end-train_end,
                       "test_points": len(table), "elapsed_seconds": round(time.monotonic()-started, 2),
                       **scores(table.SOH_true, table.SOH_pred)}
                table.to_csv(folder / "test_predictions.csv", index=False,
                             encoding="utf-8-sig")
                plot_prediction(table, dataset, name, folder)
                save_json(metrics_file, row)
            results.append(row)
            pd.DataFrame(results).to_csv(output / "all_dataset_metrics.csv", index=False,
                                         encoding="utf-8-sig")
            print(f"{dataset} {name}: RMSE={row['RMSE']:.6f}", flush=True)
    plot_metrics(results, output)
    save_json(output / "completion.json", {"complete": True, "datasets": cli.datasets,
                                           "models": cli.models})
    print(f"Metrics: {output / 'all_dataset_metrics.csv'}", flush=True)


if __name__ == "__main__":
    main()
