"""Compare observed-cycle-gap TimeBridge with the existing CS2_35 L64/H8 run.

Four variants, three seeds, the same chronological 50/10/10/10/20 split.
Only historical cycle numbers enter the new encoder. Test labels are never
used for training, model selection, or the residual MLP input.
"""
from pathlib import Path
import argparse
import hashlib
import json
import logging
import shutil
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from residual_training import load, dump, digest, seed_all, train_corrector, evaluate, forecast_origins
from wavelet_residual import audit_predictions
from legacy_wavelet_experiment import plot_predictions

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "results/CS2_other_wavelet_mlp_ablation_L64_H8/20261127_131717_086306"
NAMES = ("TimeBridge", "TimeBridge-MLP", "TimeBridge-CycleGap", "TimeBridge-CycleGap-MLP")
COLORS = ("#75808B", "#D19737", "#247CB4", "#248E75")
SEEDS = (2026, 2027, 2028)
LOG = logging.getLogger("cycle_gap")


class CycleGapTimeBridge(nn.Module):
    """Add historical spacing to each variable's patch before the encoder."""

    def __init__(self, config, builder):
        super().__init__()
        self.backbone = builder(config)
        self.history = config.seq_len
        self.channels = config.enc_in
        self.patch_count = self.backbone.num_p
        self.gap_projection = nn.Linear(2, config.d_model, bias=False)
        nn.init.zeros_(self.gap_projection.weight)

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None):
        values, cycles = x_enc[..., :self.channels], x_enc[..., self.channels]
        if values.shape[1] != self.history:
            raise ValueError("Unexpected history length")
        if torch.any(cycles[:, 1:] <= cycles[:, :-1]):
            raise ValueError("Historical cycles must increase")
        gaps = torch.cat((torch.zeros_like(cycles[:, :1]),
                          torch.log1p((cycles[:, 1:] - cycles[:, :-1] - 1).clamp_min(0))), dim=1)
        row_offset = torch.arange(-self.history + 1, 1, device=cycles.device, dtype=cycles.dtype)
        extra_distance = (cycles - cycles[:, -1:] - row_offset) / self.history
        spacing = torch.stack((gaps, extra_distance), dim=-1)
        spacing = spacing.reshape(len(values), self.patch_count, self.history // self.patch_count, 2).mean(2)

        mean = values.mean(1, keepdim=True).detach()
        std = values.std(1, keepdim=True).detach()
        normalized = (values - mean) / (std + 1e-5)
        if x_mark_enc is None:
            x_mark_enc = torch.zeros((*values.shape[:-1], 4), dtype=values.dtype, device=values.device)
        patches = self.backbone.embedding(normalized, x_mark_enc)
        correction = self.gap_projection(spacing)[:, None, :, :]
        patches = torch.cat((patches[:, :self.channels] + correction, patches[:, self.channels:]), dim=1)
        encoded = self.backbone.encoder(patches)[0][:, :self.channels]
        decoded = self.backbone.decoder(encoded).transpose(-1, -2)
        return decoded * std + mean


def add_cycles(windows, origins, cycles, history=64):
    past = np.stack([cycles[o-history:o] for o in origins]).astype(np.float32)
    if not np.all(np.diff(past, axis=1) > 0):
        raise ValueError("Invalid historical cycles")
    return np.concatenate((windows, past[..., None]), axis=-1).astype(np.float32)


def predictions(model, values, cycles, start, end, device, with_gaps):
    origins = np.arange(start, end, 8, dtype=int)
    transform = (lambda windows, selected: add_cycles(windows, selected, cycles)) if with_gaps else None
    forecasts = forecast_origins(model, values, origins, 64, device, transform)
    pred = np.concatenate([forecasts[i, :min(8, end-o)] for i, o in enumerate(origins)])
    origin_rows = np.repeat(origins, 8)[:end-start]
    return pred, origin_rows


def fit_gap_model(m, frame, values, cycles, processor, args, bounds, folder, device):
    seed_all(args.seed)
    config = m.config_for(args, 8, "TimeBridge-Original")
    model = CycleGapTimeBridge(config, m.build_plain_timebridge).float().to(device)
    train_origins = np.arange(64, bounds[0]-8+1, dtype=int)
    x = np.stack([values[o-64:o] for o in train_origins])
    x = add_cycles(x, train_origins, cycles)
    y = np.stack([values[o:o+8, -1] for o in train_origins])
    loader = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)),
                        batch_size=args.batch_size, shuffle=True, num_workers=0,
                        generator=torch.Generator().manual_seed(args.seed))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    best, best_epoch, best_state, stale = float("inf"), 0, None, 0
    history = []
    for epoch in range(1, args.epochs+1):
        model.train()
        total = 0.0
        for batch, target in loader:
            batch, target = batch.to(device), target.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = (model(batch)[:, :, -1] - target).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * len(batch)
        val_pred, _ = predictions(model, values, cycles, bounds[0], bounds[1], device, True)
        val_mse = float(np.mean((val_pred - values[bounds[0]:bounds[1], -1])**2))
        history.append({"epoch": epoch, "train_mse_scaled": total/len(x), "validation_mse_scaled": val_mse})
        if np.isfinite(val_mse) and val_mse < best:
            best, best_epoch, stale = val_mse, epoch, 0
            best_state = {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}
        else:
            stale += 1
        if epoch == 1 or epoch % 10 == 0 or stale >= args.patience:
            LOG.info("seed=%d gap epoch=%d train=%.6f val=%.6f best=%d", args.seed,
                     epoch, total/len(x), val_mse, best_epoch)
        if stale >= args.patience:
            break
    if best_state is None:
        raise FloatingPointError("No finite gap model")
    model.load_state_dict(best_state)
    pd.DataFrame(history).to_csv(folder/"training_history.csv", index=False)
    torch.save({"model_state_dict": best_state, "model_config": vars(config),
                "preprocessing": processor.state(), "best_epoch": best_epoch,
                "train_end": bounds[0], "validation_end": bounds[1], "horizon": 8,
                "input": "11 scaled health/SOH values plus actual historical cycle number",
                "gap_features": "log1p(missing cycles since previous observed row), normalized excess distance",
                "parameters": {key: getattr(args, key) for key in m.SEARCH_SPACE}}, folder/"best_model.pt")
    return model, best_epoch


def make_table(frame, pred, origin_rows, processor, start):
    rows = np.arange(start, len(frame))
    return pd.DataFrame({"cycle": frame.cycle.iloc[start:].to_numpy(int),
                         "SOH_true": frame.SOH.iloc[start:].to_numpy(float),
                         "SOH_pred": pred * processor.std[-1] + processor.mean[-1],
                         "forecast_origin_row": origin_rows,
                         "last_observed_cycle": frame.cycle.to_numpy(int)[origin_rows-1],
                         "horizon_step": rows-origin_rows+1})


def bar_plot(summary, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    x = np.arange(len(NAMES))
    for ax, metric in zip(axes.flat, ("MAE", "RMSE", "MAPE", "R2")):
        means = np.array([summary.loc[name, f"{metric}_mean"] for name in NAMES])
        stds = np.array([summary.loc[name, f"{metric}_std"] for name in NAMES])
        bars = ax.bar(x, means, yerr=stds, capsize=4, color=COLORS)
        ax.bar_label(bars, labels=[f"{v:.5f}" for v in means], fontsize=9, padding=4)
        lo, hi = min(0, float(np.min(means-stds))), float(np.max(means+stds))
        span = max(hi-lo, 0.001)
        ax.set_ylim(lo-.1*span if lo<0 else 0, hi+.25*span)
        ax.set(title=metric, xticks=x, xticklabels=["Original", "Original + MLP", "Cycle gap", "Cycle gap + MLP"])
        ax.tick_params(axis="x", labelsize=9)
        ax.grid(axis="y", alpha=.15)
    fig.suptitle("CS2_35 | L64, H8 | 3 seeds")
    fig.tight_layout()
    fig.savefig(output/"model_performance_mean_std.png", dpi=220)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--output-root", type=Path, default=ROOT/"results/CS2_35_cycle_gap_L64_H8")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    cli = parser.parse_args()
    if cli.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    device = torch.device("cuda" if cli.device == "auto" and torch.cuda.is_available() else
                          "cpu" if cli.device == "auto" else cli.device)
    torch.set_num_threads(2)
    output = cli.output_root/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(output/"run.log", encoding="utf-8")])
    m = load("cycle_gap_base", cli.reference/"timebridge_backbone.py")
    cfg = json.loads((cli.reference/"run_config.json").read_text(encoding="utf-8"))
    frame_path = cli.reference/"CS2_35/health_factors.csv"
    frame = pd.read_csv(frame_path)
    if not np.isfinite(frame.SOH).all() or not np.all(np.diff(frame.cycle)>0):
        raise ValueError("Invalid measured labels or cycle order")
    cycles = frame.cycle.to_numpy(int)
    bounds = [int(len(frame)*p) for p in (.5, .6, .7, .8)]
    processor = m.TrainOnlyPreprocessor()
    values = processor.fit_transform(frame, bounds[0])
    (output/"CS2_35").mkdir()
    dump(output/"run_config.json", {"dataset": "CS2_35", "models": NAMES, "seeds": SEEDS,
         "history": 64, "horizon": 8, "bounds": bounds, "parameters": cfg["parameters"],
         "split": [.5,.1,.1,.1,.2], "MAPE": "ratio", "new_DBO": False,
         "reference": str(cli.reference), "data_sha256": hashlib.sha256(frame_path.read_bytes()).hexdigest(),
         "historical_cycle_gaps_only": True})
    shutil.copy2(Path(__file__), output/Path(__file__).name)
    rows = []
    LOG.info("Output: %s; rows=%d; bounds=%s; gaps=%d", output, len(frame), bounds,
             int(np.count_nonzero(np.diff(cycles)>1)))
    for seed in SEEDS:
        seed_folder = output/"CS2_35"/f"seed_{seed}"/"horizon_08"
        seed_folder.mkdir(parents=True)
        args = SimpleNamespace(**{**cfg["arguments"], **cfg["parameters"],
                                  "battery": "CS2_35", "seed": seed, "device": str(device)})
        ref_seed = cli.reference/"CS2_35"/f"seed_{seed}"/"horizon_08"
        original_ckpt = torch.load(ref_seed/"TimeBridge"/"best_model.pt", map_location="cpu", weights_only=True)
        if original_ckpt["train_end"] != bounds[0] or original_ckpt["validation_end"] != bounds[1]:
            raise ValueError("Reference split mismatch")
        if original_ckpt["parameters"] != cfg["parameters"]:
            raise ValueError("Reference parameter mismatch")
        for key in ("fill", "mean", "std"):
            np.testing.assert_allclose(original_ckpt["preprocessing"][key], processor.state()[key], atol=1e-10, rtol=0)
        original = m.build_plain_timebridge(SimpleNamespace(**original_ckpt["model_config"]))
        original.load_state_dict(original_ckpt["model_state_dict"])
        original.to(device).eval()
        original_pred, original_origins = predictions(original, values, cycles, bounds[-1], len(frame), device, False)
        original_table = make_table(frame, original_pred, original_origins, processor, bounds[-1])
        np.testing.assert_allclose(original_table.SOH_pred,
                                   pd.read_csv(ref_seed/"TimeBridge/test_predictions.csv").SOH_pred,
                                   atol=1e-6, rtol=0)
        original_mlp_ckpt = torch.load(ref_seed/"TimeBridge-MLP"/"best_corrector.pt",
                                       map_location="cpu", weights_only=True)
        from residual_training import ResidualMLP
        original_mlp = ResidualMLP(64, 11, 8)
        original_mlp.load_state_dict(original_mlp_ckpt["model_state_dict"])
        original_mlp.to(device).eval()
        replay, _ = evaluate(original, original_mlp, values, frame, 8, bounds[-1], processor, device)
        original_mlp_table = replay["TimeBridge-MLP"]
        np.testing.assert_allclose(original_mlp_table.SOH_pred,
                                   pd.read_csv(ref_seed/"TimeBridge-MLP/test_predictions.csv").SOH_pred,
                                   atol=1e-6, rtol=0)
        for param in original.parameters():
            param.requires_grad_(False)
        for param in original_mlp.parameters():
            param.requires_grad_(False)
        tables = {"TimeBridge": original_table, "TimeBridge-MLP": original_mlp_table}
        folder = seed_folder/"TimeBridge-CycleGap"
        folder.mkdir()
        gap_model, gap_epoch = fit_gap_model(m, frame, values, cycles, processor, args, bounds, folder, device)
        gap_ckpt = torch.load(folder/"best_model.pt", map_location="cpu", weights_only=True)
        gap_replay = CycleGapTimeBridge(SimpleNamespace(**gap_ckpt["model_config"]), m.build_plain_timebridge)
        gap_replay.load_state_dict(gap_ckpt["model_state_dict"])
        gap_replay.to(device).eval()
        gap_pred, gap_origins = predictions(gap_replay, values, cycles, bounds[-1], len(frame), device, True)
        tables["TimeBridge-CycleGap"] = make_table(frame, gap_pred, gap_origins, processor, bounds[-1])
        gap_hash = digest(gap_replay)
        for param in gap_replay.parameters():
            param.requires_grad_(False)
        correction_folder = seed_folder/"TimeBridge-CycleGap-MLP"
        correction_folder.mkdir()
        transform = lambda windows, selected: add_cycles(windows, selected, cycles)
        mlp, info = train_corrector(gap_replay, values, args, 8, bounds, correction_folder,
                                    device, base_input_transform=transform)
        corrected, components = evaluate(gap_replay, mlp, values, frame, 8, bounds[-1],
                                         processor, device, base_input_transform=transform)
        tables["TimeBridge-CycleGap-MLP"] = corrected["TimeBridge-MLP"]
        components.to_csv(correction_folder/"forecast_components.csv", index=False)
        if digest(gap_replay) != gap_hash:
            raise ValueError("Base model changed during correction")
        for name in NAMES:
            table = tables[name]
            audit_predictions(table, frame, 8, bounds[-1])
            dest = seed_folder/name
            dest.mkdir(exist_ok=True)
            table.to_csv(dest/"test_predictions.csv", index=False, encoding="utf-8-sig")
            epoch = (original_ckpt["best_epoch"] if name == NAMES[0] else
                     original_mlp_ckpt["best_epoch"] if name == NAMES[1] else
                     gap_epoch if name == NAMES[2] else info["best_epoch"])
            row = {"dataset": "CS2_35", "seed": seed, "horizon": 8, "model": name,
                   "test_points": len(table), **m.metrics(table.SOH_true, table.SOH_pred),
                   "best_epoch": epoch}
            rows.append(row)
            dump(dest/"metrics.json", row)
            LOG.info("seed=%d %-25s MAE=%.6f RMSE=%.6f MAPE=%.6f best=%d",
                     seed, name, row["MAE"], row["RMSE"], row["MAPE"], epoch)
        plot_predictions(frame, tables, "CS2_35", seed_folder, names=NAMES, colors=COLORS)
        dump(seed_folder/"verification.json", {"passed": True, "reference_predictions_replayed": True,
             "gap_checkpoint_reloaded": True, "frozen_gap_model_sha256": gap_hash,
             "test_targets_are_measured": True, "future_cycle_numbers_not_in_model_input": True})
    metrics = pd.DataFrame(rows)
    metrics.to_csv(output/"all_seed_metrics.csv", index=False, encoding="utf-8-sig")
    summary = metrics.groupby("model", sort=False).agg(**{
        f"{metric}_{stat}": (metric, stat) for metric in ("MAE", "RMSE", "MAPE", "R2")
        for stat in ("mean", "std")})
    summary.to_csv(output/"mean_std_metrics.csv", encoding="utf-8-sig")
    bar_plot(summary, output)
    lines = ["# CS2_35 observed-cycle-gap comparison", "",
             "L64/H8; seeds 2026, 2027, 2028; same previously selected TimeBridge parameters.",
             "Original checkpoints replayed; gap model trained anew. Each base uses the same plain residual MLP protocol.",
             "Only cycle numbers before each forecast origin enter the gap model. MAPE is a ratio.", "",
             "| Model | MAE mean +/- SD | RMSE mean +/- SD | MAPE mean +/- SD | R2 mean +/- SD |",
             "|---|---:|---:|---:|---:|"]
    for name in NAMES:
        row = summary.loc[name]
        lines.append("| " + name + " | " + " | ".join(
            f"{row[f'{metric}_mean']:.6f} +/- {row[f'{metric}_std']:.6f}"
            for metric in ("MAE", "RMSE", "MAPE", "R2")) + " |")
    (output/"summary.md").write_text("\n".join(lines), encoding="utf-8")
    LOG.info("Complete: %s", output)


if __name__ == "__main__":
    main()
