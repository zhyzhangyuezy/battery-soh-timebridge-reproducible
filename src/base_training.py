"""Four-arm per-battery TimeBridge/MLP ablation with standard vs chaotic DBO.

The two optimizers share the same DBO updates, search space, fitness, maximum
budget and per-candidate training seed. Initialization is selectable.
"""
from pathlib import Path
import argparse
import gc
import hashlib
import json
import logging
import shutil
import sys
from datetime import datetime
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dung_beetle_optimizer import dung_beetle_optimize
from legacy_grn_optimizer import decode, encode
from residual_training import (
    load, dump, digest, seed_all, forecast_origins, build_samples,
    evaluate, ResidualMLP,
)
from wavelet_residual import audit_predictions
from legacy_wavelet_experiment import plot_predictions
from cycle_gap import make_table
from data_sources import (
    CS37_ROOT, DATASETS, EXCLUDED_CYCLES, FEATURE_ROOT,
    check_extraction, data_path, inspect_data, read_json,
)

REFERENCE = ROOT/"src"
NAMES = ("Paper-TimeBridge", "Paper-TimeBridge-MLP", "Standard-DBO-MLP", "Chaotic-DBO-MLP")
COLORS = ("#75808B", "#D19737", "#247CB4", "#248E75")
SEEDS = (2004,)
PAPER_WEATHER = {
    "seq_len": 64, "learning_rate": .0001, "d_model": 128,
    "dropout": 0.0, "attn_dropout": .15, "batch_size": 32,
    "ia_layers": 1, "ca_layers": 1, "d_ff": 128, "n_heads": 8,
    "period": 4, "num_p": 12, "stable_len": 6,
    "mlp_hidden": 32, "mlp_dropout": .1,
}
LOG = logging.getLogger("chaotic_dbo_ablation")


def make_search_space(module, continuous_mlp_dropout=False, separate_mlp_learning_rate=False,
                      fixed_mlp_dropout=None, mlp_dropout_min=0.0):
    if not np.isfinite(mlp_dropout_min) or not 0 <= mlp_dropout_min < 0.3:
        raise ValueError("MLP dropout lower bound must be in [0, 0.3)")
    space = {key: value for key, value in module.SEARCH_SPACE.items()
             if key not in ("seq_len", "ia_layers", "ca_layers")}
    space["dropout"] = {"min": 0.0, "max": .3}
    space["attn_dropout"] = {"min": 0.0, "max": .3}
    space["num_p"] = [2, 4, 8, 12]
    space.update(mlp_hidden=[16, 32, 64],
                 mlp_dropout=({"min": mlp_dropout_min, "max": 0.3}
                              if continuous_mlp_dropout else
                              [value for value in (0.0, 0.1, 0.2)
                               if value >= mlp_dropout_min]))
    if separate_mlp_learning_rate:
        space["mlp_learning_rate"] = {"min": 1e-5, "max": 1e-3, "scale": "log10"}
    if fixed_mlp_dropout is not None:
        if not np.isfinite(fixed_mlp_dropout) or not 0 <= fixed_mlp_dropout < 1:
            raise ValueError("Fixed MLP dropout must be a finite probability in [0, 1)")
        del space["mlp_dropout"]
    return space


def decode_parameters(position, space, fixed_mlp_dropout=None):
    params = {**decode(position, space, 64), "ia_layers": 1, "ca_layers": 1}
    if fixed_mlp_dropout is not None:
        params["mlp_dropout"] = fixed_mlp_dropout
    return params


def corrector_learning_rate(args):
    # Older experiments supply only learning_rate and retain their old behavior.
    return getattr(args, "mlp_learning_rate", args.learning_rate)


def chaotic_population(seed, population, dimensions):
    """Logistic-map positions; DBO itself still uses its usual RNG stream."""
    x = float(np.random.default_rng(seed).uniform(.1, .9))
    result = []
    for i in range(100+population*dimensions):
        x = 4*x*(1-x)
        if i >= 100:
            result.append(x)
    positions = np.asarray(result).reshape(population, dimensions)
    if not np.isfinite(positions).all() or np.unique(positions).size < population:
        raise ValueError("Degenerate chaotic population")
    return np.clip(positions, 1e-6, 1-1e-6)


def fit_base(m, values, args, bounds, device, epochs, patience, *, input_transform=None):
    seed_all(args.seed)
    horizon = getattr(args, "horizon", 8)
    config = m.config_for(args, horizon, "TimeBridge-Original")
    config.attn_dropout = args.attn_dropout
    model = m.build_plain_timebridge(config).float().to(device)
    origins = np.arange(64, bounds[0]-horizon+1, dtype=int)
    windows = m.BlockWindows(values, origins, 64, horizon)
    if input_transform is not None:
        inputs = np.stack([values[origin-64:origin] for origin in origins])
        targets = np.stack([values[origin:origin+horizon, -1] for origin in origins])
        windows = TensorDataset(torch.from_numpy(input_transform(inputs, origins)),
                                torch.from_numpy(targets))
    loader = DataLoader(windows,
                        batch_size=args.batch_size, shuffle=True, num_workers=0,
                        generator=torch.Generator().manual_seed(args.seed))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  weight_decay=args.weight_decay)
    best, best_epoch, best_state, stale = float("inf"), 0, None, 0
    records = []
    for epoch in range(1, epochs+1):
        model.train()
        total = 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = (model(x, None, None, None)[:, :, -1]-y).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite base loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item()*len(x)
        if input_transform is None:
            prediction, _ = m.forecast_blocks(model, values, 64, horizon,
                                              bounds[0], bounds[1], device)
        else:
            val_origins = np.arange(bounds[0], bounds[1], horizon, dtype=int)
            predictions = forecast_origins(model, values, val_origins, 64, device,
                                           base_input_transform=input_transform)
            prediction = predictions.ravel()[:bounds[1]-bounds[0]].astype(float)
        validation = float(np.mean((prediction-values[bounds[0]:bounds[1], -1])**2))
        records.append({"epoch": epoch, "train_mse_scaled": total/len(origins),
                        "validation_mse_scaled": validation})
        if np.isfinite(validation) and validation < best:
            best, best_epoch, stale = validation, epoch, 0
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
        else:
            stale += 1
        if patience is not None and stale >= patience:
            break
    if best_state is None:
        raise FloatingPointError("No finite base checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    return model, config, best_epoch, best, records


def fit_corrector(base, values, args, bounds, device, epochs, patience, *, input_transform=None,
                  soh_lags=(), history_groups=8):
    horizon = getattr(args, "horizon", 8)
    fit_origins = np.arange(bounds[1], bounds[2]-horizon+1, dtype=int)
    select_origins = np.arange(bounds[2], bounds[3], horizon, dtype=int)
    base_fit = forecast_origins(base, values, fit_origins, 64, device,
                                base_input_transform=input_transform)
    base_select = forecast_origins(base, values, select_origins, 64, device,
                                   base_input_transform=input_transform)
    x, y, _, _ = build_samples(values, fit_origins, 64, horizon, base_fit, bounds[2])
    vx, vy, vmask, _ = build_samples(values, select_origins, 64, horizon,
                                     base_select, bounds[3])
    if input_transform is not None:
        x = input_transform(x, fit_origins)
        vx = input_transform(vx, select_origins)
    seed_all(args.seed)
    mlp = ResidualMLP(64, 11, horizon, hidden=args.mlp_hidden,
                      dropout=args.mlp_dropout, soh_lags=soh_lags,
                      history_groups=history_groups).to(device)
    loader = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(base_fit),
                                      torch.from_numpy(y-base_fit)),
                        batch_size=args.batch_size, shuffle=True, num_workers=0,
                        generator=torch.Generator().manual_seed(args.seed))
    vx, vb, vy, vmask = [torch.from_numpy(a).to(device) for a in (vx, base_select, vy, vmask)]
    optimizer = torch.optim.AdamW(mlp.parameters(), lr=corrector_learning_rate(args),
                                  weight_decay=args.weight_decay)

    def validation_mse():
        mlp.eval()
        with torch.no_grad():
            error = vb+mlp(vx, vb)-vy
            return float((error.square()*vmask).sum()/vmask.sum())

    best, best_epoch, stale = validation_mse(), 0, 0
    best_state = {key: value.detach().cpu().clone() for key, value in mlp.state_dict().items()}
    records = [{"epoch": 0, "train_residual_mse": None, "validation_mse": best}]
    for epoch in range(1, epochs+1):
        mlp.train()
        total = 0.0
        for batch, base_pred, residual in loader:
            batch, base_pred, residual = batch.to(device), base_pred.to(device), residual.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = (mlp(batch, base_pred)-residual).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite MLP loss")
            loss.backward()
            nn.utils.clip_grad_norm_(mlp.parameters(), 1.0)
            optimizer.step()
            total += loss.item()*len(batch)
        validation = validation_mse()
        records.append({"epoch": epoch, "train_residual_mse": total/len(x),
                        "validation_mse": validation})
        if np.isfinite(validation) and validation < best:
            best, best_epoch, stale = validation, epoch, 0
            best_state = {key: value.detach().cpu().clone()
                          for key, value in mlp.state_dict().items()}
        else:
            stale += 1
        if patience is not None and stale >= patience:
            break
    if not np.isfinite(best):
        raise FloatingPointError("No finite MLP checkpoint")
    mlp.load_state_dict(best_state)
    mlp.eval()
    return mlp, best_epoch, best, records


def test_tables(base, mlp, values, frame, processor, device):
    tables, _ = evaluate(base, mlp, values, frame, mlp.horizon, int(len(frame)*.8),
                         processor, device)
    return tables["TimeBridge"], tables["TimeBridge-MLP"]


def performance_plot(summary, output, dataset, names=NAMES, horizon=8):
    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    x = np.arange(len(names))
    for ax, metric in zip(axes.flat, ("MAE", "RMSE", "MAPE", "R2")):
        means = np.array([summary.loc[name, f"{metric}_mean"] for name in names])
        stds = np.nan_to_num(np.array([summary.loc[name, f"{metric}_std"] for name in names]))
        bars = ax.bar(x, means, yerr=stds, capsize=4, color=COLORS)
        ax.bar_label(bars, labels=[f"{value:.5f}" for value in means], padding=4, fontsize=9)
        low, high = min(0, float(np.min(means-stds))), float(np.max(means+stds))
        span = max(high-low, .001)
        ax.set_ylim(low-.1*span if low<0 else 0, high+.25*span)
        ax.set(title=metric, xticks=x,
               xticklabels=("Paper TimeBridge", "+ MLP", "+ standard DBO",
                            "+ adaptive chaotic DBO" if names[-1].startswith("Adaptive")
                            else "+ chaotic DBO"))
        ax.grid(axis="y", alpha=.15)
    fig.suptitle(f"{dataset} | L64, H{horizon} | seed {SEEDS[0]}")
    fig.tight_layout()
    fig.savefig(output/"model_performance_mean_std.png", dpi=220)
    plt.close(fig)


def search_plot(search_rows, output, chaotic_label="chaotic"):
    data = pd.DataFrame(search_rows)
    fig, ax = plt.subplots(figsize=(10, 5))
    for method, color in (("standard", COLORS[2]), (chaotic_label, COLORS[3])):
        part = data[data.algorithm.eq(method)]
        curves = np.stack([g.sort_values("evaluation").best_validation_rmse.to_numpy(float)
                           for _, g in part.groupby("seed")])
        x = np.arange(1, curves.shape[1]+1)
        ax.plot(x, curves.mean(0), color=color, label=method)
        ax.fill_between(x, curves.min(0), curves.max(0), color=color, alpha=.12)
    ax.set(xlabel="Objective evaluations", ylabel="Best MLP-selection RMSE (SOH)",
           title="DBO search convergence")
    ax.legend(frameon=False)
    ax.grid(alpha=.15)
    fig.tight_layout()
    fig.savefig(output/"search_convergence.png", dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default="CS2_35")
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--feature-root", type=Path, default=FEATURE_ROOT)
    parser.add_argument("--cs37-root", type=Path, default=CS37_ROOT)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--horizon", type=int, choices=(4, 8), default=8)
    parser.add_argument("--population", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=15)
    parser.add_argument("--dbo-patience", type=int, default=5,
                        help="Stop DBO after this many generations without meaningful improvement")
    parser.add_argument("--dbo-min-generations", type=int, default=6)
    parser.add_argument("--dbo-min-delta", type=float, default=1e-4,
                        help="Minimum meaningful improvement in validation RMSE (SOH units)")
    parser.add_argument("--search-epochs", type=int, default=30)
    parser.add_argument("--search-patience", type=int, default=6)
    parser.add_argument("--no-search-early-stop", action="store_true",
                        help="Run every DBO generation and every search-training epoch")
    parser.add_argument("--continuous-mlp-dropout", action="store_true",
                        help="Search MLP dropout continuously from 0 to 0.3")
    parser.add_argument("--fixed-mlp-dropout", type=float,
                        help="Fix MLP dropout in all MLP arms and remove it from the search")
    parser.add_argument("--mlp-dropout-min", type=float, default=0.0,
                        help="Minimum searched MLP dropout; default retains the original range")
    parser.add_argument("--separate-mlp-learning-rate", action="store_true",
                        help="Search a separate MLP learning rate logarithmically from 1e-5 to 1e-3")
    parser.add_argument("--init-mode", choices=("paper_warm_start", "generated"),
                        default="paper_warm_start",
                        help="DBO population initialization; generated inserts no paper candidate")
    parser.add_argument("--adaptive-chaotic-dbo", action="store_true",
                        help="Use elite preservation and stagnation-triggered perturbation in the chaotic arm")
    parser.add_argument("--perturb-patience", type=int, default=3)
    parser.add_argument("--perturb-fraction", type=float, default=0.25)
    cli = parser.parse_args()
    if (cli.fixed_mlp_dropout is not None and
            (not np.isfinite(cli.fixed_mlp_dropout) or not 0 <= cli.fixed_mlp_dropout < 1)):
        parser.error("Fixed MLP dropout must be in [0, 1)")
    if (not np.isfinite(cli.mlp_dropout_min) or
            not 0 <= cli.mlp_dropout_min < 0.3):
        parser.error("MLP dropout lower bound must be in [0, 0.3)")
    if (cli.population < 8 or min(cli.iterations, cli.search_epochs, cli.search_patience,
                                   cli.dbo_patience, cli.dbo_min_generations) < 1 or
            cli.dbo_min_generations > cli.iterations or not np.isfinite(cli.dbo_min_delta) or
            cli.dbo_min_delta < 0 or cli.perturb_patience < 1 or
            not 0 < cli.perturb_fraction < 1):
        parser.error("Invalid search budget")
    if (cli.adaptive_chaotic_dbo and not cli.no_search_early_stop and
            cli.perturb_patience >= cli.dbo_patience):
        parser.error("Perturbation patience must be shorter than DBO early-stop patience")
    names = (NAMES[:3] + ("Adaptive-Chaotic-DBO-MLP",)
             if cli.adaptive_chaotic_dbo else NAMES)
    chaotic_label = "adaptive_chaotic" if cli.adaptive_chaotic_dbo else "chaotic"
    if cli.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    if cli.output_root is None:
        suffix = "adaptive_chaotic_dbo_ablation" if cli.adaptive_chaotic_dbo else "chaotic_dbo_ablation"
        if cli.fixed_mlp_dropout is not None:
            suffix += f"_fixed_mlp_dropout_{cli.fixed_mlp_dropout:g}"
        cli.output_root = ROOT/"results"/f"{cli.dataset}_{suffix}_L64_H{cli.horizon}"
    device = torch.device("cuda" if cli.device == "auto" and torch.cuda.is_available() else
                          "cpu" if cli.device == "auto" else cli.device)
    torch.set_num_threads(2)
    output = cli.output_root/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(output/"run.log", encoding="utf-8")])
    m = load("chaos_base", cli.reference/"timebridge_backbone.py")
    cfg = json.loads((cli.reference/"run_config.json").read_text(encoding="utf-8"))
    target_config = (cfg if cli.dataset == "CS2_35" else
                     read_json(cli.cs37_root/"run_config.json") if cli.dataset == "CS2_37" else
                     read_json(cli.feature_root/"run_config.json"))
    check_extraction(cfg, target_config, cli.dataset)
    frame_path = data_path(cli, cli.dataset)
    provenance = inspect_data(frame_path, EXCLUDED_CYCLES.get(cli.dataset, ()))
    frame = pd.read_csv(frame_path)
    if provenance["excluded_cycles"]:
        frame = frame.loc[~frame.cycle.isin(provenance["excluded_cycles"])].reset_index(drop=True)
    if len(frame) != provenance["accepted_rows"]:
        raise ValueError("Accepted cycle count changed")
    if not np.isfinite(frame.SOH).all() or not np.all(np.diff(frame.cycle)>0):
        raise ValueError("Invalid measured data")
    bounds = provenance["bounds"]
    processor = m.TrainOnlyPreprocessor()
    values = processor.fit_transform(frame, bounds[0])
    space = make_search_space(m, cli.continuous_mlp_dropout, cli.separate_mlp_learning_rate,
                              cli.fixed_mlp_dropout, cli.mlp_dropout_min)
    initial = PAPER_WEATHER.copy()
    if cli.fixed_mlp_dropout is not None:
        initial["mlp_dropout"] = cli.fixed_mlp_dropout
    if cli.separate_mlp_learning_rate:
        initial["mlp_learning_rate"] = 1e-4
    initial_position = (encode(initial, space, 64)
                        if cli.init_mode == "paper_warm_start" else None)
    dump(output/"run_config.json", {"dataset": cli.dataset, "models": names, "seeds": SEEDS,
         "history": 64, "horizon": cli.horizon, "bounds": bounds, "search_space": space,
         "data_provenance": provenance,
         "fixed_ia_layers": 1, "fixed_ca_layers": 1,
         "fixed_mlp_dropout": cli.fixed_mlp_dropout,
         "mlp_dropout_min": cli.mlp_dropout_min,
         "search_dimensions": len(space),
         "initial_parameters": initial, "fixed_parameter_source": "scripts/TimeBridge.sh Weather block plus run.py defaults",
         "paper_adaptations": f"seq_len 720->64, pred_len 96/192/336/720->{cli.horizon}, period 48->4 to retain 16 input patches, enc_in 21->11; MLP has no paper parameters",
         "fixed_training_protocol": "100 epochs/patience 15 and the existing chronological split for all four arms",
         "population": cli.population, "iterations": cli.iterations,
         "dbo_early_stop_patience": cli.dbo_patience,
         "dbo_early_stop_min_generations": cli.dbo_min_generations,
         "dbo_early_stop_min_delta": cli.dbo_min_delta,
         "adaptive_chaotic_dbo": cli.adaptive_chaotic_dbo,
         "perturb_patience": cli.perturb_patience if cli.adaptive_chaotic_dbo else None,
         "perturb_fraction": cli.perturb_fraction if cli.adaptive_chaotic_dbo else None,
         "elite_preserved": cli.adaptive_chaotic_dbo,
         "evaluation_budget_per_algorithm_seed": cli.population*cli.iterations,
         "search_epochs": cli.search_epochs, "search_patience": cli.search_patience,
         "search_early_stop": not cli.no_search_early_stop,
         "separate_mlp_learning_rate": cli.separate_mlp_learning_rate,
         "full_epochs": cfg["arguments"]["epochs"], "full_patience": cfg["arguments"]["patience"],
         "fitness": "MLP-selection RMSE in original SOH units, after base fit/select and MLP fit",
         "init_mode": cli.init_mode,
         "chaos": ("logistic map r=4, 100 burn-in, same adapted-paper warm start at individual 1"
                   if initial_position is not None else
                   "logistic map r=4, 100 burn-in; all chaotic individuals generated"),
         "split": [.5,.1,.1,.1,.2], "MAPE": "ratio", "reference": str(cli.reference),
         "data_sha256": hashlib.sha256(frame_path.read_bytes()).hexdigest()})
    for path in (Path(__file__), ROOT/"src/dung_beetle_optimizer.py", ROOT/"run.py", ROOT/"src/TimeBridge.sh",
                 ROOT/"src/residual_training.py",
                 cli.reference/"timebridge_backbone.py"):
        shutil.copy2(path, output/path.name)
    rows, search_rows = [], []
    LOG.info("Output: %s; rows=%d; split=%s; dimensions=%d", output, len(frame), bounds, len(space))
    for seed in SEEDS:
        seed_folder = output/cli.dataset/f"seed_{seed}"/f"horizon_{cli.horizon:02d}"
        seed_folder.mkdir(parents=True)
        fixed_args = SimpleNamespace(**{**cfg["arguments"], **initial,
                                        "seed": seed, "device": str(device), "horizon": cli.horizon})
        base, fixed_config, fixed_base_epoch, fixed_base_loss, fixed_base_history = fit_base(
            m, values, fixed_args, bounds, device, fixed_args.epochs, fixed_args.patience)
        mlp, fixed_mlp_epoch, fixed_mlp_loss, fixed_mlp_history = fit_corrector(
            base, values, fixed_args, bounds, device, fixed_args.epochs, fixed_args.patience)
        fixed_folder = seed_folder/"paper_fixed_checkpoints"
        fixed_folder.mkdir()
        torch.save({"model_state_dict": {k: v.detach().cpu().clone() for k, v in base.state_dict().items()},
                    "model_config": vars(fixed_config), "parameters": initial,
                    "best_epoch": fixed_base_epoch, "validation_mse_scaled": fixed_base_loss,
                    "preprocessing": processor.state(), "bounds": bounds}, fixed_folder/"best_model.pt")
        torch.save({"model_state_dict": {k: v.detach().cpu().clone() for k, v in mlp.state_dict().items()},
                    "mlp_hidden": fixed_args.mlp_hidden,
                    "mlp_dropout": fixed_args.mlp_dropout, "best_epoch": fixed_mlp_epoch,
                    "mlp_learning_rate": corrector_learning_rate(fixed_args),
                    "validation_mse_scaled": fixed_mlp_loss, "bounds": bounds}, fixed_folder/"best_corrector.pt")
        pd.DataFrame(fixed_base_history).to_csv(fixed_folder/"base_training_history.csv", index=False)
        pd.DataFrame(fixed_mlp_history).to_csv(fixed_folder/"mlp_training_history.csv", index=False)
        original, corrected = test_tables(base, mlp, values, frame, processor, device)
        tables = {names[0]: original, names[1]: corrected}
        fixed_base_replay = m.build_plain_timebridge(fixed_config)
        fixed_base_replay.load_state_dict(torch.load(fixed_folder/"best_model.pt",
                                                map_location="cpu", weights_only=True)["model_state_dict"])
        fixed_base_replay.to(device).eval()
        fixed_mlp_replay = ResidualMLP(64, 11, cli.horizon, hidden=fixed_args.mlp_hidden,
                                        dropout=fixed_args.mlp_dropout)
        fixed_mlp_replay.load_state_dict(torch.load(fixed_folder/"best_corrector.pt",
                                                map_location="cpu", weights_only=True)["model_state_dict"])
        fixed_mlp_replay.to(device).eval()
        replay_original, replay_corrected = test_tables(fixed_base_replay, fixed_mlp_replay,
                                                        values, frame, processor, device)
        np.testing.assert_allclose(replay_original.SOH_pred, original.SOH_pred, atol=1e-6, rtol=0)
        np.testing.assert_allclose(replay_corrected.SOH_pred, corrected.SOH_pred, atol=1e-6, rtol=0)
        del fixed_base_replay, fixed_mlp_replay
        del base, mlp

        cache = {}
        for algorithm, name in (("standard", names[2]), (chaotic_label, names[3])):
            search_folder = seed_folder/name
            search_folder.mkdir()
            calls = []

            def objective(position):
                params = decode_parameters(position, space, cli.fixed_mlp_dropout)
                key = json.dumps(params, sort_keys=True)
                cached = key in cache
                if not cached:
                    args = SimpleNamespace(**{**cfg["arguments"], **params,
                                              "seed": seed, "device": str(device), "horizon": cli.horizon})
                    base_model = None
                    try:
                        base_model, _, base_epoch, _, _ = fit_base(
                            m, values, args, bounds, device, cli.search_epochs,
                            None if cli.no_search_early_stop else cli.search_patience)
                        _, mlp_epoch, val_mse, _ = fit_corrector(
                            base_model, values, args, bounds, device,
                            cli.search_epochs,
                            None if cli.no_search_early_stop else cli.search_patience)
                        score = float(np.sqrt(val_mse)*processor.std[-1])
                        cache[key] = {"fitness": score, "base_epoch": base_epoch,
                                      "mlp_epoch": mlp_epoch, "error": None}
                    except (FloatingPointError, torch.cuda.OutOfMemoryError) as exc:
                        cache[key] = {"fitness": None, "base_epoch": None,
                                      "mlp_epoch": None, "error": str(exc)}
                    finally:
                        if base_model is not None:
                            del base_model
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                result = cache[key]
                step = len(calls)+1
                record = {"seed": seed, "algorithm": algorithm, "evaluation": step,
                          "generation": (step-1)//cli.population+1, "individual": (step-1)%cli.population+1,
                          **params, **result, "cached": cached}
                calls.append(record)
                if step == 1 or step % 5 == 0:
                    LOG.info("seed=%d %s evaluation=%d/%d score=%s cached=%s", seed, algorithm,
                             step, cli.population*cli.iterations, result["fitness"], cached)
                return float(result["fitness"]) if result["fitness"] is not None else float("inf")

            initial_positions = (chaotic_population(seed, cli.population, len(space))
                                 if algorithm != "standard" else
                                 np.random.default_rng(seed).random((cli.population, len(space))))
            recorded_positions = np.asarray(initial_positions).copy()
            if initial_position is not None:
                recorded_positions[0] = initial_position
            dump(search_folder/"initial_population.json", {
                "algorithm": algorithm, "init_mode": cli.init_mode, "seed": seed,
                "parameter_order": list(space),
                "positions": recorded_positions.tolist(),
                "parameters": [decode_parameters(row, space, cli.fixed_mlp_dropout)
                               for row in recorded_positions]})
            generation_events = []
            best_position, best_fitness = dung_beetle_optimize(
                objective, len(space), population=cli.population, iterations=cli.iterations,
                seed=seed, initial_position=initial_position, initial_positions=initial_positions,
                early_stop_patience=None if cli.no_search_early_stop else cli.dbo_patience,
                early_stop_min_iterations=cli.dbo_min_generations,
                early_stop_min_delta=cli.dbo_min_delta,
                adaptive_stagnation_patience=(cli.perturb_patience
                    if algorithm == "adaptive_chaotic" else None),
                preserve_elite=algorithm == "adaptive_chaotic",
                perturb_fraction=cli.perturb_fraction,
                on_generation=lambda generation, best, stale, perturbed:
                    generation_events.append({"generation": generation, "best_fitness": best,
                                              "stale_generations": stale, "perturbed": perturbed}))
            dump(search_folder/"generation_events.json", generation_events)
            best_params = decode_parameters(best_position, space, cli.fixed_mlp_dropout)
            running_best = float("inf")
            for record in calls:
                if record["fitness"] is not None:
                    running_best = min(running_best, record["fitness"])
                record["best_validation_rmse"] = running_best
            pd.DataFrame(calls).to_csv(search_folder/"search_history.csv", index=False, encoding="utf-8-sig")
            search_rows.extend(calls)
            dump(search_folder/"best_parameters.json", {"parameters": best_params,
                 "validation_rmse": best_fitness, "objective_calls": len(calls),
                 "generations_completed": len(calls)//cli.population,
                 "early_stopped": len(calls) < cli.population*cli.iterations,
                 "unique_candidates": len({json.dumps({key: record[key] for key in best_params},
                                                       sort_keys=True) for record in calls})})
            LOG.info("seed=%d %s best validation RMSE=%.6f", seed, algorithm, best_fitness)

            args = SimpleNamespace(**{**cfg["arguments"], **best_params,
                                      "seed": seed, "device": str(device), "horizon": cli.horizon})
            final_base, model_config, base_epoch, base_loss, base_history = fit_base(
                m, values, args, bounds, device, args.epochs, args.patience)
            final_mlp, mlp_epoch, mlp_loss, mlp_history = fit_corrector(
                final_base, values, args, bounds, device, args.epochs, args.patience)
            base_hash = digest(final_base)
            _, table = test_tables(final_base, final_mlp, values, frame, processor, device)
            tables[name] = table
            torch.save({"model_state_dict": {key: value.detach().cpu().clone()
                                             for key, value in final_base.state_dict().items()},
                        "model_config": vars(model_config), "parameters": best_params,
                        "base_best_epoch": base_epoch, "base_validation_mse_scaled": base_loss,
                        "preprocessing": processor.state(), "bounds": bounds},
                       search_folder/"best_model.pt")
            torch.save({"model_state_dict": {key: value.detach().cpu().clone()
                                             for key, value in final_mlp.state_dict().items()},
                        "mlp_hidden": args.mlp_hidden, "mlp_dropout": args.mlp_dropout,
                        "mlp_learning_rate": corrector_learning_rate(args),
                        "best_epoch": mlp_epoch, "validation_mse_scaled": mlp_loss,
                        "base_frozen": True, "bounds": bounds}, search_folder/"best_corrector.pt")
            pd.DataFrame(base_history).to_csv(search_folder/"base_training_history.csv", index=False)
            pd.DataFrame(mlp_history).to_csv(search_folder/"mlp_training_history.csv", index=False)
            replay_base = m.build_plain_timebridge(SimpleNamespace(**model_config.__dict__))
            replay_base.load_state_dict(torch.load(search_folder/"best_model.pt",
                                                  map_location="cpu", weights_only=True)["model_state_dict"])
            replay_base.to(device).eval()
            replay_mlp = ResidualMLP(64, 11, cli.horizon, hidden=args.mlp_hidden, dropout=args.mlp_dropout)
            replay_mlp.load_state_dict(torch.load(search_folder/"best_corrector.pt",
                                                   map_location="cpu", weights_only=True)["model_state_dict"])
            replay_mlp.to(device).eval()
            _, replayed = test_tables(replay_base, replay_mlp, values, frame, processor, device)
            np.testing.assert_allclose(replayed.SOH_pred, table.SOH_pred, atol=1e-6, rtol=0)
            if digest(final_base) != base_hash:
                raise ValueError("Base changed during MLP training or testing")
            dump(search_folder/"verification.json", {"passed": True,
                 "checkpoint_replayed": True, "base_frozen_sha256": base_hash,
                 "search_fitness_from_mlp_selection_only": True,
                 "future_test_targets_not_in_model_input": True})
            del final_base, final_mlp, replay_base, replay_mlp
            gc.collect()

        for name in names:
            destination = seed_folder/name
            destination.mkdir(exist_ok=True)
            table = tables[name]
            audit_predictions(table, frame, cli.horizon, bounds[-1])
            table.to_csv(destination/"test_predictions.csv", index=False, encoding="utf-8-sig")
            row = {"dataset": cli.dataset, "seed": seed, "horizon": cli.horizon, "model": name,
                   "test_points": len(table), **m.metrics(table.SOH_true, table.SOH_pred)}
            rows.append(row)
            dump(destination/"metrics.json", row)
            LOG.info("seed=%d %-20s MAE=%.6f RMSE=%.6f MAPE=%.6f", seed, name,
                     row["MAE"], row["RMSE"], row["MAPE"])
        plot_predictions(frame, tables, cli.dataset, seed_folder, names=names, colors=COLORS,
                         prediction_linestyle="-")
    metrics = pd.DataFrame(rows)
    metrics.to_csv(output/"all_seed_metrics.csv", index=False, encoding="utf-8-sig")
    search_data = pd.DataFrame(search_rows)
    search_data.to_csv(output/"all_search_evaluations.csv", index=False, encoding="utf-8-sig")
    summary = metrics.groupby("model", sort=False).agg(**{
        f"{metric}_{stat}": (metric, stat) for metric in ("MAE", "RMSE", "MAPE", "R2")
        for stat in ("mean", "std")})
    summary.to_csv(output/"mean_std_metrics.csv", encoding="utf-8-sig")
    performance_plot(summary, output, cli.dataset, names, cli.horizon)
    search_plot(search_rows, output, chaotic_label)
    lines = ["# TimeBridge + plain MLP: " +
             ("adaptive chaotic DBO" if cli.adaptive_chaotic_dbo else "chaotic DBO") +
             " ablation", "",
             f"{cli.dataset} L64/H{cli.horizon}; seed {SEEDS[0]} only; 50/10/10/10/20 chronological split.",
             "A/B use adapted paper Weather parameters, trained and checkpoint-replayed here. C/D optimize identical base and MLP search spaces.",
             (f"MLP dropout is fixed at {cli.fixed_mlp_dropout:g} in every MLP arm; "
              f"DBO searches {len(space)} other parameters."
              if cli.fixed_mlp_dropout is not None else "MLP dropout is included in the search space."),
             (f"Each DBO run evaluates exactly {cli.population}x{cli.iterations} positions."
              if cli.no_search_early_stop else
              f"Each DBO run has a maximum {cli.population}x{cli.iterations} budget; early stopping may reduce actual evaluations."),
             (f"Search candidates train all {cli.search_epochs} epochs; the best validation checkpoint is restored."
              if cli.no_search_early_stop else
              f"DBO early stop: at least {cli.dbo_min_generations} generations, then {cli.dbo_patience} stagnant generations (minimum improvement {cli.dbo_min_delta:g} RMSE)."),
             "Integrated and Cointegrated Attention are each fixed at one layer for every arm; DBO does not search their depths.",
             ("First individual in both is the adapted paper parameter set; remaining chaotic candidates use logistic-map initialization."
              if initial_position is not None else
              "All standard DBO individuals are uniformly random; all chaotic DBO individuals use logistic-map initialization."),
             (f"Adaptive chaotic DBO preserves one historical elite and perturbs the worst "
              f"{cli.perturb_fraction:.0%} after {cli.perturb_patience} stagnant generations."
              if cli.adaptive_chaotic_dbo else
              "Chaotic DBO uses the original DBO updates after initialization."),
             "Search fitness is MLP-selection RMSE. Final test is evaluated after selection only. MAPE is a ratio.", "",
             "Single-seed exploratory result: standard deviations are not estimable.", "",
             "| Model | MAE | RMSE | MAPE | R2 |",
             "|---|---:|---:|---:|---:|"]
    for name in names:
        value = summary.loc[name]
        lines.append("| " + name + " | " + " | ".join(
            f"{value[f'{metric}_mean']:.6f}"
            for metric in ("MAE", "RMSE", "MAPE", "R2")) + " |")
    (output/"summary.md").write_text("\n".join(lines), encoding="utf-8")
    dump(output/"completion.json", {"complete": True, "dataset": cli.dataset,
                                    "seeds": SEEDS, "output": str(output)})
    LOG.info("Complete: %s", output)


if __name__ == "__main__":
    main()
