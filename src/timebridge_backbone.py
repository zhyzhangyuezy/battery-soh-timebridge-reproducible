"""CS2_37: original TimeBridge vs conditional GRN gated SOH change prediction.

Complete standalone program; direct 8/16/32/64/128 accepted-record forecasts.
All fits share saved backbone and optimizer hyperparameters (32-step default).
No new DBO. Fixed patch. Chronological 60/20/20, validation-only early stopping.
Prediction = latest observed SOH + GRN_gate(feature,state,h)*predicted_delta.
The extrapolated trend branch and learned rate selector have been removed.
Historical slopes and variability remain context; no trend is extrapolated.
Each delta is relative to the same last observed SOH; do not cumulatively sum.
The TFT-style GRN uses historical state as context, and SOH encoder features plus
forecast position as its main input. GLU, skip connection and LayerNorm operate
on 32-dimensional features; a separate Sigmoid readout generates each step's gate.
Gate initialization 0.5; delta head zero-initialized; initial last-observation forecast.
This adapts a TFT component (arXiv:1912.09363), not the full TFT architecture.

No future observations inside each block; observed history updates between blocks.
H and slopes count accepted records, not original cycle intervals. SOH interpolation
is for drawing only. Metrics use measured test labels; MAPE is a ratio.
Run: python timebridge_backbone.py
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import logging
import random
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
import re
from scipy.integrate import cumulative_trapezoid
from scipy.signal import savgol_filter
from tqdm.auto import tqdm

LOGGER = logging.getLogger("battery")

PROGRESS_FORMAT = "{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} {unit} {postfix}"

FEATURES = [f"HI{i}" for i in range(1, 11)]

FEATURE_INFO = {
    "HI1": "恒流充电时间 / s",
    "HI2": "恒流充电电压曲线面积 / V*s",
    "HI3": "恒压充电时间 / s",
    "HI4": "恒流充电 IC 曲线峰值 / Ah/V",
    "HI5": "IC 峰值对应电压 / V",
    "HI6": "IC 曲线覆盖面积 / Ah",
    "HI7": "放电电压降至截止电压的时间 / s",
    "HI8": "整个放电阶段最大电压变化斜率 max(abs(dV/dt)) / V/s",
    "HI9": "放电电压 3.8V 至 3.4V 的时长 / s",
    "HI10": "放电阶段平均内阻 / Ohm",
}

ALIASES = {
    "cycle": ["Cycle_Index", "Cycle Index", "Cycle"],
    "step": ["Step_Index", "Step Index", "Step"],
    "time": ["Test_Time(s)", "Test Time (s)", "Test_Time", "Time(s)"],
    "voltage": ["Voltage(V)", "Voltage (V)", "Voltage"],
    "current": ["Current(A)", "Current (A)", "Current"],
    "resistance": ["Internal_Resistance(Ohm)", "Internal Resistance (Ohm)",
                   "Internal_Resistance", "Resistance(Ohm)"],
    "date": ["Date_Time", "Date Time", "DateTime"],
    "point": ["Data_Point", "Data Point"],
}

def hampel_capacity(values, window=5, n_sigma=3.0, mad_epsilon=1e-6):
    """只参照前 window 个有效容量；MAD 为零时不自动将变化判为异常。"""
    if (window < 3 or not np.isfinite(n_sigma) or n_sigma <= 0
            or not np.isfinite(mad_epsilon) or mad_epsilon <= 0):
        raise ValueError("window >= 3，n_sigma 与 mad_epsilon 必须为正数")
    values = np.asarray(values, dtype=float)
    if values.ndim != 1:
        raise ValueError("容量必须是一维序列")
    history, records = [], []
    for value in values:
        valid = bool(np.isfinite(value) and value > 0)
        record = {"capacity_hampel_evaluated": False, "capacity_hampel_flag": False,
                  "capacity_history_median_ah": np.nan, "capacity_history_mad_ah": np.nan,
                  "capacity_hampel_threshold_ah": np.nan, "capacity_deviation_ah": np.nan,
                  "capacity_delta_ah": float(value - history[-1]) if valid and history else np.nan,
                  "capacity_increase": bool(valid and history and value > history[-1]),
                  "capacity_hampel_status": "warmup" if valid else "invalid_capacity"}
        if valid and len(history) >= window:
            previous = np.array(history[-window:])
            median = float(np.median(previous))
            mad = float(np.median(np.abs(previous - median)))
            record.update(capacity_history_median_ah=median, capacity_history_mad_ah=mad,
                          capacity_deviation_ah=float(value - median))
            if mad > mad_epsilon:
                threshold = n_sigma * 1.4826 * mad
                flag = bool(abs(value - median) > threshold)
                record.update(capacity_hampel_evaluated=True, capacity_hampel_flag=flag,
                              capacity_hampel_threshold_ah=threshold,
                              capacity_hampel_status="review" if flag else "within_threshold")
            else:
                record["capacity_hampel_status"] = "zero_mad_no_auto_flag"
        records.append(record)
        if valid:
            # 被标记的容量尚未证实错误，仍保留在后续历史中。
            history.append(float(value))
    return records

def discharge_diagnostics(time, voltage, *, spike_threshold=0.15, return_tolerance=0.03,
                          min_interval=1e-6, short_interval_ratio=0.05,
                          slope_warning=0.05):
    """完整放电阶段最大绝对斜率与可疑测量标记；不删除或修正电压。"""
    time, voltage = np.asarray(time, dtype=float), np.asarray(voltage, dtype=float)
    if time.ndim != 1 or voltage.shape != time.shape or len(time) < 3:
        raise ValueError("时间和电压必须为等长一维数组，至少 3 个点")
    if not np.isfinite(time).all() or not np.isfinite(voltage).all():
        raise ValueError("时间和电压必须为有限值")
    if (not np.isfinite([spike_threshold, return_tolerance, min_interval,
                         short_interval_ratio, slope_warning]).all()
            or spike_threshold <= 0 or return_tolerance < 0 or min_interval <= 0
            or not 0 <= short_interval_ratio <= 1 or slope_warning <= 0):
        raise ValueError("诊断阈值无效")
    dt, dv = np.diff(time), np.diff(voltage)
    if not np.all(dt > 0):
        raise ValueError("放电时间必须严格递增")
    slope = dv / dt
    k = int(np.argmax(np.abs(slope)))
    spikes = ((dv[:-1] * dv[1:] < 0)
              & (np.minimum(np.abs(dv[:-1]), np.abs(dv[1:])) >= spike_threshold)
              & (np.abs(voltage[2:] - voltage[:-2]) <= return_tolerance))
    spike_points = np.flatnonzero(spikes) + 1
    short_limit = max(min_interval, short_interval_ratio * float(np.median(dt)))
    peak_short = bool(dt[k] < short_limit)
    peak_spike = bool(np.any((spike_points == k) | (spike_points == k + 1)))
    reasons = []
    if peak_short:
        reasons.append("hi8_peak_short_interval")
    if peak_spike:
        reasons.append("hi8_peak_near_voltage_spike")
    if abs(slope[k]) > slope_warning:
        reasons.append("hi8_large_slope")
    if len(spike_points):
        reasons.append("discharge_voltage_spike_suspected")
    return {
        "HI8": float(abs(slope[k])), "hi8_peak_index": k,
        "hi8_signed_slope": float(slope[k]),
        "hi8_time_start": float(time[k]), "hi8_time_end": float(time[k + 1]),
        "hi8_voltage_start": float(voltage[k]), "hi8_voltage_end": float(voltage[k + 1]),
        "hi8_dt": float(dt[k]), "hi8_median_dt": float(np.median(dt)),
        "hi8_peak_short_interval": peak_short, "hi8_peak_near_spike": peak_spike,
        "voltage_spike_count": int(len(spike_points)),
        "hi8_review_needed": bool(reasons), "hi8_review_reason": "|".join(reasons),
    }

def build_plain_timebridge(config):
    """原项目 TimeBridge 模型与所需层的原始定义；保留其计算结构。"""
    import math
    from math import sqrt
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from einops import rearrange
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt


    class PatchEmbed(nn.Module):
        def __init__(self, args, num_p=1, d_model=None):
            super(PatchEmbed, self).__init__()
            self.num_p = num_p
            self.patch = args.seq_len // self.num_p
            self.d_model = args.d_model if d_model is None else d_model

            self.proj = nn.Sequential(
                nn.Linear(self.patch, self.d_model, False),
                nn.Dropout(args.dropout)
            )

        def forward(self, x, x_mark):
            x = torch.cat([x, x_mark], dim=-1).transpose(-1, -2)
            x = self.proj(x.reshape(*x.shape[:-1], self.num_p, self.patch))
            return x


    class TSMixer(nn.Module):
        def __init__(self, attention, d_model, n_heads):
            super(TSMixer, self).__init__()

            self.attention = attention
            self.q_proj = nn.Linear(d_model, d_model)
            self.k_proj = nn.Linear(d_model, d_model)
            self.v_proj = nn.Linear(d_model, d_model)
            self.out = nn.Linear(d_model, d_model)
            self.n_heads = n_heads

        def forward(self, q, k, v, res=False, attn=None):
            B, L, _ = q.shape
            _, S, _ = k.shape
            H = self.n_heads

            q = self.q_proj(q).reshape(B, L, H, -1)
            k = self.k_proj(k).reshape(B, S, H, -1)
            v = self.v_proj(v).reshape(B, S, H, -1)

            out, attn = self.attention(
                q, k, v,
                res=res, attn=attn
            )
            out = out.view(B, L, -1)

            return self.out(out), attn


    class ResAttention(nn.Module):
        def __init__(self, attention_dropout=0.1, scale=None, attn_map=False, nst=False):
            super(ResAttention, self).__init__()

            self.nst = nst
            self.scale = scale
            self.attn_map = attn_map
            self.dropout = nn.Dropout(attention_dropout)

        def forward(self, queries, keys, values, res=False, attn=None):
            B, L, H, E = queries.shape
            _, S, _, D = values.shape
            scale = self.scale or 1. / sqrt(E)

            scores = torch.einsum("blhe,bshe->bhls", queries, keys)
            attn_map = torch.softmax(scale * scores, dim=-1)
            if self.attn_map is True:
                heat_map = attn_map.reshape(32, -1, H, L, S)
                for b in range(heat_map.shape[0]):
                    for c in range(heat_map.shape[1]):
                        h_map = heat_map[b, c, 0, ...].detach().cpu().numpy()
                        # plt.savefig(heat_map, f'{b} sample {c} channel')

                        plt.figure(figsize=(10, 8), dpi=200)
                        plt.imshow(h_map, cmap='Reds', interpolation='nearest')
                        plt.colorbar()

                        # 设置X轴和Y轴的标签为黑体文字
                        plt.rcParams['font.family'] = 'serif'
                        plt.rcParams['font.serif'] = ['Times New Roman']
                        plt.xlabel('Key Time Patch', fontsize=14)
                        plt.ylabel('Query Time Patch', fontsize=14)
                        plt.tight_layout()
                        if self.nst is True:
                            plt.savefig(f'./time map/{b}_sample_{c}_channel.png')
                        else:
                            plt.savefig(f'./stable time map/{b}_sample_{c}_channel.png')
                        # 关闭当前图形窗口
                        plt.close()
            A = self.dropout(attn_map)
            V = torch.einsum("bhls,bshd->blhd", A, values)

            return V.contiguous(), A


    class TSEncoder(nn.Module):
        def __init__(self, attn_layers):
            super(TSEncoder, self).__init__()
            self.attn_layers = nn.ModuleList(attn_layers)

        def forward(self, x, attn_mask=None, tau=None, delta=None):
            # x [B, L, D]
            attns = []
            for attn_layer in self.attn_layers:
                x, attn = attn_layer(x, attn_mask=attn_mask, tau=tau, delta=delta)
                attns.append(attn)
            return x, attns


    def PeriodNorm(x, period_len=6):
        if len(x.shape) == 3:
            x = x.unsqueeze(-2)
        b, c, n, t = x.shape
        x_patch = [x[..., period_len - 1 - i:-i + t] for i in range(0, period_len)]
        x_patch = torch.stack(x_patch, dim=-1)

        mean = x_patch.mean(4)
        mean = F.pad(mean.reshape(b * c, n, -1),
                     mode='replicate', pad=(period_len - 1, 0)).reshape(b, c, n, -1)
        out = x - mean
        return out.squeeze(-2)


    class IntAttention(nn.Module):
        def __init__(self, attention, d_model, d_ff=None, stable_len=8, attn_map=False,
                     dropout=0.1, activation="relu", stable=True, enc_in=None):
            super(IntAttention, self).__init__()
            self.stable = stable
            self.stable_len = stable_len
            self.attn_map = attn_map
            d_ff = d_ff or 4 * d_model
            self.attention = attention

            self.fc1 = nn.Linear(d_model, d_ff)
            self.fc2 = nn.Linear(d_ff, d_model)
            self.norm1 = nn.LayerNorm(d_model)
            self.norm2 = nn.LayerNorm(d_model)
            self.dropout = nn.Dropout(dropout)
            self.activation = F.relu if activation == "relu" else F.gelu

        def forward(self, x, attn_mask=None, tau=None, delta=None):
            new_x = self.temporal_attn(x)
            x = x + self.dropout(new_x)

            y = x = self.norm1(x)
            y = self.dropout(self.activation(self.fc1(y)))
            y = self.dropout(self.fc2(y))

            return self.norm2(x + y), None

        def temporal_attn(self, x):
            b, c, n, d = x.shape
            new_x = x.reshape(-1, n, d)

            qk = new_x
            if self.stable:
                with torch.no_grad():
                    qk = PeriodNorm(new_x, self.stable_len)
            new_x = self.attention(qk, qk, new_x)[0]
            new_x = new_x.reshape(b, c, n, d)
            return new_x


    class PatchSampling(nn.Module):
        def __init__(self, attention, d_model, d_ff=None, dropout=0.1, activation="relu",
                     in_p=30, out_p=4, stable=False, stable_len=8):
            super(PatchSampling, self).__init__()

            d_ff = d_ff or 4 * d_model
            self.in_p = in_p
            self.out_p = out_p
            self.stable = stable
            self.stable_len = stable_len

            self.attention = attention
            self.conv1 = nn.Conv1d(
                self.in_p, self.out_p, 1, 1, 0, bias=False)
            self.conv2 = nn.Conv1d(
                self.out_p + 1, self.out_p, 1, 1, 0, bias=False)

            self.fc1 = nn.Linear(d_model, d_ff)
            self.fc2 = nn.Linear(d_ff, d_model)
            self.norm1 = nn.LayerNorm(d_model)
            self.norm2 = nn.LayerNorm(d_model)
            self.dropout = nn.Dropout(dropout)
            self.activation = F.relu if activation == "relu" else F.gelu

        def forward(self, x, attn_mask=None, tau=None, delta=None):
            new_x = self.down_attn(x)
            y = x = self.norm1(new_x)

            y = self.dropout(self.activation(self.fc1(y)))
            y = self.dropout(self.fc2(y))

            return self.norm2(x + y), None

        def down_attn(self, x):
            b, c, n, d = x.shape
            x = x.reshape(-1, n, d)
            new_x = self.conv1(x)
            new_x = self.conv2(torch.cat(
                [new_x, x.mean(-2, keepdim=True)], dim=-2)) + new_x
            new_x = self.attention(new_x, x, x)[0] + self.dropout(new_x)
            return new_x.reshape(b, c, -1, d)


    class CointAttention(nn.Module):
        def __init__(self, attention, d_model, d_ff=None, axial=True, stable_len=8,
                     dropout=0.1, activation="relu", stable=True, enc_in=None, ):
            super(CointAttention, self).__init__()

            self.stable = stable
            self.stable_len = stable_len
            d_ff = d_ff or 4 * d_model

            self.axial_func = axial
            self.attention1 = attention
            self.attention2 = copy.deepcopy(attention)

            self.num_rc = math.ceil((enc_in + 4) ** 0.5)
            self.pad_ch = nn.ConstantPad1d(
                (0, self.num_rc ** 2 - (enc_in + 4)), 0)

            self.fc1 = nn.Linear(d_model, d_ff)
            self.fc2 = nn.Linear(d_ff, d_model)
            self.norm0 = nn.LayerNorm(d_model)
            self.norm1 = nn.LayerNorm(d_model)
            self.norm2 = nn.LayerNorm(d_model)
            self.dropout = nn.Dropout(dropout)
            self.activation = F.relu if activation == "relu" else F.gelu

        def forward(self, x, attn_mask=None, tau=None, delta=None):
            if self.axial_func is True:
                new_x = self.axial_attn(x)
            else:
                new_x = self.full_attn(x)
            x = x + self.dropout(new_x)

            y = x = self.norm1(x)
            y = self.dropout(self.activation(self.fc1(y)))
            y = self.dropout(self.fc2(y))

            return self.norm2(x + y), None

        def axial_attn(self, x):
            b, c, n, d = x.shape

            new_x = rearrange(x, 'b c n d -> (b n) c d')
            new_x = (self.pad_ch(new_x.transpose(-1, -2))
                     .transpose(-1, -2).reshape(-1, self.num_rc, d))
            new_x = self.attention1(new_x, new_x, new_x)[0]
            new_x = rearrange(new_x, '(b r) c d -> (b c) r d', r=self.num_rc)
            new_x = self.attention2(new_x, new_x, new_x)[0] + new_x

            new_x = rearrange(new_x, '(b n c) r d -> b (r c) n d', b=b, n=n)
            return new_x[:, :c, ...]

        def full_attn(self, x):
            b, c, n, d = x.shape
            new_x = rearrange(x, 'b c n d -> (b n) c d')
            new_x = self.attention1(new_x, new_x, new_x)[0]
            new_x = rearrange(new_x, '(b n) c d -> b c n d', b=b, n=n)
            return new_x[:, :c, :]


    class Model(nn.Module):
        def __init__(self, configs):
            super(Model, self).__init__()

            self.revin = configs.revin  # long-term with temporal

            self.c_in = configs.enc_in
            self.period = configs.period
            self.seq_len = configs.seq_len
            self.pred_len = configs.pred_len
            self.num_p = self.seq_len // self.period
            if configs.num_p is None:
                configs.num_p = self.num_p

            self.embedding = PatchEmbed(configs, num_p=self.num_p)

            layers = self.layers_init(configs)
            self.encoder = TSEncoder(layers)

            out_p = self.num_p if configs.pd_layers == 0 else configs.num_p
            self.decoder = nn.Sequential(
                nn.Flatten(start_dim=-2),
                nn.Linear(out_p * configs.d_model, configs.pred_len, bias=False)
            )

        def layers_init(self, configs):
            integrated_attention = [IntAttention(
                TSMixer(ResAttention(attention_dropout=configs.attn_dropout), configs.d_model, configs.n_heads),
                configs.d_model, configs.d_ff, dropout=configs.dropout, stable_len=configs.stable_len,
                activation=configs.activation, stable=True, enc_in=self.c_in
            ) for i in range(configs.ia_layers)]

            patch_sampling = [PatchSampling(
                TSMixer(ResAttention(attention_dropout=configs.attn_dropout), configs.d_model, configs.n_heads),
                configs.d_model, configs.d_ff, stable=False, stable_len=configs.stable_len,
                in_p=self.num_p if i == 0 else configs.num_p, out_p=configs.num_p,
                dropout=configs.dropout, activation=configs.activation
            ) for i in range(configs.pd_layers)]

            cointegrated_attention = [CointAttention(
                TSMixer(ResAttention(attention_dropout=configs.attn_dropout),
                        configs.d_model, configs.n_heads),
                configs.d_model, configs.d_ff, dropout=configs.dropout,
                activation=configs.activation, stable=False, enc_in=self.c_in, stable_len=configs.stable_len,
            ) for i in range(configs.ca_layers)]

            return [*integrated_attention, *patch_sampling, *cointegrated_attention]

        def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
            if x_mark_enc is None:
                x_mark_enc = torch.zeros((*x_enc.shape[:-1], 4), device=x_enc.device)

            mean, std = (x_enc.mean(1, keepdim=True).detach(),
                         x_enc.std(1, keepdim=True).detach())
            x_enc = (x_enc - mean) / (std + 1e-5)

            x_enc = self.embedding(x_enc, x_mark_enc)
            enc_out = self.encoder(x_enc)[0][:, :self.c_in, ...]
            dec_out = self.decoder(enc_out).transpose(-1, -2)

            return dec_out * std + mean

        def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
            dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
            return dec_out[:, -self.pred_len:, :]

    class ConditionalGRN(nn.Module):
        """TFT-style contextual gated residual feature transform.

        Main input [B,H,D], historical context [B,S], result [B,H,K].
        LayerNorm acts over K features, before the scalar gate projection.
        """

        def __init__(self, input_dim, context_dim, hidden_dim=32, dropout=0.1):
            super().__init__()
            self.input_projection = nn.Linear(input_dim, hidden_dim)
            self.context_projection = nn.Linear(context_dim, hidden_dim, bias=False)
            self.hidden_projection = nn.Linear(hidden_dim, hidden_dim)
            self.skip_projection = nn.Linear(input_dim, hidden_dim)
            self.dropout = nn.Dropout(dropout)
            self.glu_projection = nn.Linear(hidden_dim, 2*hidden_dim)
            self.normalization = nn.LayerNorm(hidden_dim)

        def forward(self, inputs, context):
            hidden = F.elu(self.input_projection(inputs)
                           + self.context_projection(context)[:, None, :])
            hidden = self.dropout(self.hidden_projection(hidden))
            value, gate_logit = self.glu_projection(hidden).chunk(2, dim=-1)
            gated_hidden = value*torch.sigmoid(gate_logit)
            return self.normalization(self.skip_projection(inputs)+gated_hidden)


    class GRNDeltaTimeBridge(nn.Module):
        """Latest observation + conditional-GRN gated future changes.

        Original fixed-patch encoder; historical slopes are context only.
        """

        def __init__(self, configs):
            super().__init__()
            self.backbone = Model(configs)
            self.seq_len = configs.seq_len
            self.pred_len = configs.pred_len
            self.c_in = configs.enc_in
            if self.seq_len < 2:
                raise ValueError("At least two historical records are required")
            self.slope_windows = tuple(sorted({min(w, self.seq_len) for w in (8, 16, 32)}))
            self.state_dim = 5*self.c_in + len(self.slope_windows) + 1
            # Zero initial change: initially repeat the latest observed value.
            nn.init.zeros_(self.backbone.decoder[-1].weight)
            with torch.random.fork_rng(devices=[]):
                self.feature_projection = nn.Linear(configs.d_model, configs.d_model)
                self.step_projection = nn.Linear(2, configs.d_model)
                self.horizon_grn = ConditionalGRN(
                    configs.d_model, self.state_dim, hidden_dim=32,
                    dropout=configs.dropout)
                self.gate_output = nn.Linear(32, 1)
                # Exact initial scalar weight 0.5 for comparison with the MLP gate.
                nn.init.zeros_(self.gate_output.weight)
                nn.init.zeros_(self.gate_output.bias)
            self.last_components = None

        def historical_state(self, x):
            window_std = x.std(dim=1, unbiased=False).clamp_min(1e-4)
            slopes = []
            for length in self.slope_windows:
                positions = torch.arange(length, device=x.device, dtype=x.dtype)
                positions = positions-positions.mean()
                # Least-squares slope of each variable over observed history only.
                slope = (x[:, -length:]*positions[None, :, None]).sum(dim=1)
                slopes.append(slope/positions.square().sum())
            slopes = torch.stack(slopes, dim=-1)  # [B, C, S]
            diff = x[:, 1:]-x[:, :-1]
            soh_slopes = slopes[:, -1]*self.seq_len/window_std[:, -1, None]
            # Short-minus-long slope is an indicator of a changing decline rate.
            rate_change = soh_slopes[:, :1]-soh_slopes[:, -1:]
            state = torch.cat((x.mean(dim=1), torch.log1p(window_std),
                (x[:, -1]-x[:, 0])/window_std,
                diff.abs().mean(dim=1)/window_std,
                diff.std(dim=1, unbiased=False)/window_std,
                soh_slopes, rate_change), dim=-1).clamp(-10., 10.)
            return state

        def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
            state = self.historical_state(x_enc)
            steps = torch.arange(1, self.pred_len+1, device=x_enc.device, dtype=x_enc.dtype)
            anchor = x_enc[:, -1:, :].expand(-1, self.pred_len, -1)

            mean = x_enc.mean(dim=1, keepdim=True).detach()
            std = x_enc.std(dim=1, keepdim=True).detach()
            normalized = (x_enc-mean)/(std+1e-5)
            if x_mark_enc is None:
                x_mark_enc = torch.zeros((*x_enc.shape[:-1], 4),
                                         device=x_enc.device, dtype=x_enc.dtype)
            hidden = self.backbone.embedding(normalized, x_mark_enc)
            hidden = self.backbone.encoder(hidden)[0][:, :self.c_in]
            # Each output is a change relative to the latest observation,
            # not a per-step increment and not a residual around a trend forecast.
            # Do not add the window mean or cumulatively sum these changes.
            delta = self.backbone.decoder(hidden).transpose(-1, -2)*std
            step_features = torch.stack((steps/self.pred_len, steps/self.seq_len), dim=-1)
            # SOH channel already contains learned historical/inter-variable information.
            # Pool only its patch axis, retaining D features for contextual gating.
            pooled_soh = hidden[:, -1].mean(dim=1)
            gate_input = (self.feature_projection(pooled_soh)[:, None, :]
                          + self.step_projection(step_features)[None, :, :])
            gate_features = self.horizon_grn(gate_input, state)
            gate = torch.sigmoid(self.gate_output(gate_features))
            prediction = anchor + gate*delta
            self.last_components = {
                "anchor": anchor.detach(), "delta": delta.detach(),
                "gate": gate.detach()}
            return prediction

    if getattr(config, "grn_delta", False):
        return GRNDeltaTimeBridge(config)
    return Model(config)

def progress(iterable, desc, **kwargs):
    return tqdm(iterable, desc=desc, bar_format=PROGRESS_FORMAT,
                dynamic_ncols=True, mininterval=0.5, **kwargs)

def normalized(text):
    return re.sub(r"[^a-z0-9]", "", str(text).lower())

def canonicalize(frame):
    lookup = {normalized(c): c for c in frame.columns}
    rename = {}
    for canonical, aliases in ALIASES.items():
        for alias in aliases:
            if normalized(alias) in lookup:
                rename[lookup[normalized(alias)]] = canonical
                break
    return frame.rename(columns=rename)

def natural_key(path):
    # CALCE 常见文件名 CS2_37_6_1_11.xls：先按年月日排序。
    match = re.search(r"(\d{1,2})[_-](\d{1,2})[_-](\d{2}|\d{4})$", path.stem)
    if match:
        month, day, year = map(int, match.groups())
        year = year + 2000 if year < 100 else year
        if 1 <= month <= 12 and 1 <= day <= 31:
            return (0, year, month, day, path.name.lower())
    parts = tuple((0, int(x)) if x.isdigit() else (1, x)
                  for x in re.split(r"(\d+)", path.name.lower()))
    return (1, parts)

def parse_dates(values):
    if pd.api.types.is_numeric_dtype(values):
        # Excel 日期序列号，不把数值误识别为 Unix 纳秒。
        return pd.to_datetime(values, unit="D", origin="1899-12-30", errors="coerce")
    return pd.to_datetime(values, errors="coerce")

def load_raw_data(data_dir, sheet=None):
    if not data_dir.is_dir():
        raise FileNotFoundError(f"数据目录不存在：{data_dir}")
    paths = sorted((p for p in data_dir.rglob("*")
                    if p.suffix.lower() in {".xls", ".xlsx", ".csv"}
                    and not p.name.startswith("~$")), key=natural_key)
    if not paths:
        raise FileNotFoundError(f"{data_dir} 下没有 xls、xlsx 或 csv 原始数据。")
    required = {"cycle", "step", "time", "voltage", "current"}
    tables = []
    with progress(paths, "读取数据", unit="文件") as files:
        for path in files:
            files.set_postfix_str(path.name, refresh=False)
            if path.suffix.lower() == ".csv":
                sheets = {"csv": pd.read_csv(path)}
            else:
                with pd.ExcelFile(path) as book:
                    names = [sheet] if sheet else book.sheet_names
                    sheets = {name: pd.read_excel(book, sheet_name=name) for name in names}
            found = []
            for name, raw in sheets.items():
                frame = canonicalize(raw)
                if not required.issubset(frame.columns):
                    continue  # 忽略 Global_Info、统计汇总等非原始采样表。
                if "resistance" not in frame:
                    raise ValueError(f"{path.name}/{name} 缺少内阻列，不能计算 HI10。")
                found.append((name, frame))
            if not found:
                raise ValueError(f"{path.name} 没有完整采样表，需包含：{sorted(required)}。"
                                 "可用 --sheet 指定采样工作表。")
            # CS2_37 文件应为单电芯；避免把多个测试通道静默拼成一个电池。
            if len(found) > 1:
                raise ValueError(f"{path.name} 存在多个采样表 {[x[0] for x in found]}，"
                                 "请用 --sheet 指定 CS2_37 对应通道。")
            _, frame = found[0]
            frame = frame.copy()
            for col in required | {"resistance"}:
                frame[col] = pd.to_numeric(frame[col], errors="coerce")
            frame = frame.replace([np.inf, -np.inf], np.nan)
            if frame.empty:
                raise ValueError(f"{path.name} 没有有效采样。")
            # 保留行号与坏采样，等分配循环编号后统一清洗，避免丢失异常证据。
            frame["source"] = str(path.relative_to(data_dir))
            frame["source_row"] = np.arange(len(frame)) + 2
            if "date" in frame:
                frame["date"] = parse_dates(frame["date"])
            tables.append(frame)

    # 优先用真实日期排序文件，解决不同年份的文件名排序问题。
    if all("date" in f and f["date"].notna().all() for f in tables):
        tables.sort(key=lambda f: f["date"].min())
        raw = pd.concat(tables, ignore_index=True)
        raw = raw.sort_values("date", kind="stable")
    else:
        LOGGER.warning("部分文件缺少完整 Date_Time；使用文件名日期/自然顺序及原始行序。"
                       "请确认文件顺序与真实实验顺序一致。")
        raw = pd.concat(tables, ignore_index=True)
    raw = raw.reset_index(drop=True)
    # 不按 Cycle_Index 全局 groupby：部分文件会把循环号重新从 1 开始。
    # 相邻文件里相同的边界循环自动接续；时间回退则视为新实验片段。
    reset = raw["time"].diff().lt(0) & raw["source"].ne(raw["source"].shift())
    boundary = raw["cycle"].ne(raw["cycle"].shift()) | reset
    increments = boundary.astype(int)
    source_gap = raw["cycle"].diff()
    gap_mask = boundary & source_gap.gt(1) & source_gap.mod(1).eq(0)
    increments.loc[gap_mask] = source_gap.loc[gap_mask].astype(int)
    raw["cycle_id"] = increments.cumsum().astype(int)
    # 在删除坏采样之前分配步骤片段；去掉一行不会把单个放电段错误拆开。
    raw["stage_id"] = (boundary | raw["step"].ne(raw["step"].shift())).cumsum().astype(int)
    return raw

def trapz(y, x):
    # 同时兼容 NumPy 1.x 和 2.x。
    func = getattr(np, "trapezoid", None)
    return float(func(y, x) if func is not None else np.trapz(y, x))

def clean_stage(frame):
    # 不通过排序或保留最后一点来掩盖时间回退/同一时间的冲突测量。
    return frame

def select_stage(cycle, step, sign, threshold):
    selected = cycle.loc[(cycle["step"] == step) & (sign * cycle["current"] > threshold)]
    if selected.empty:
        return selected
    # 同一循环若出现多个相同 Step_Index，只选最长连续段，不跨静置段求导/积分。
    segment = selected["stage_id"]
    groups = [clean_stage(group) for _, group in selected.groupby(segment)]
    return max(groups, key=lambda g: g["time"].iloc[-1] - g["time"].iloc[0])

def clean_cycle_samples(cycle, args):
    """仅删除明确坏值和完全重复点；内阻坏值置空，不删除整行电压/电流。"""
    cycle = cycle.copy()
    reasons = pd.Series("", index=cycle.index, dtype=object)

    def mark(mask, reason):
        reasons.loc[mask] = reasons.loc[mask].map(lambda old: f"{old}|{reason}" if old else reason)

    core = ["cycle", "step", "time", "voltage", "current"]
    mark(cycle[core].isna().any(axis=1), "nonfinite_core_value")
    mark(cycle["cycle"].lt(0) | cycle["cycle"].mod(1).ne(0)
         | cycle["step"].lt(0) | cycle["step"].mod(1).ne(0), "invalid_cycle_or_step")
    mark(cycle["time"].lt(0), "negative_time")
    mark(cycle["voltage"].le(args.voltage_min) | cycle["voltage"].gt(args.voltage_max),
         "voltage_out_of_physical_bounds")
    mark(cycle["current"].abs().gt(args.max_abs_current), "current_out_of_physical_bounds")
    wrong_charge = cycle["step"].isin([args.cc_step, args.cv_step]) & cycle["current"].lt(-args.current_threshold)
    wrong_discharge = cycle["step"].eq(args.discharge_step) & cycle["current"].gt(args.current_threshold)
    mark(wrong_charge | wrong_discharge, "unexpected_stage_current_polarity")
    # 完全相同的测量只保留一份；同一时刻不同测量留给时间冲突检查。
    duplicate = cycle.duplicated(subset=core + ["resistance"], keep="first") & reasons.eq("")
    mark(duplicate, "duplicate_sample")
    dropped = reasons.ne("")
    removed = cycle.loc[dropped, ["source", "source_row", "cycle_id", *core, "resistance"]].copy()
    removed["reason"] = reasons.loc[dropped]
    hard_bad = dropped & ~duplicate
    # 删除阶段端点会使容量积分少算，不能把缩短后的曲线当成完整循环。
    endpoint_bad = 0
    for step in (args.cc_step, args.cv_step, args.discharge_step):
        phase = cycle.loc[cycle["step"].eq(step)]
        if not phase.empty:
            endpoint_bad += int(hard_bad.loc[phase.index[0]])
            if len(phase) > 1:
                endpoint_bad += int(hard_bad.loc[phase.index[-1]])
    cleaned = cycle.loc[~dropped].copy()
    invalid_r = (cleaned["resistance"].isna() | cleaned["resistance"].le(0)
                 | cleaned["resistance"].gt(args.max_resistance))
    resistance_issues = cleaned.loc[invalid_r,
        ["source", "source_row", "cycle_id", *core, "resistance"]].copy()
    resistance_issues["reason"] = "invalid_or_missing_resistance_set_to_nan"
    cleaned.loc[invalid_r, "resistance"] = np.nan
    info = {
        "raw_samples": len(cycle), "kept_samples": len(cleaned),
        "removed_samples": int(dropped.sum()), "duplicate_samples": int(duplicate.sum()),
        "invalid_samples": int(hard_bad.sum()),
        "invalid_fraction": float(hard_bad.sum() / max(len(cycle) - duplicate.sum(), 1)),
        "invalid_resistance_samples": int(invalid_r.sum()),
        "invalid_stage_endpoints": endpoint_bad,
    }
    return cleaned, removed, resistance_issues, info

def check_stage(stage, name, args, *, duration_only=False):
    times = stage["time"].to_numpy(float)
    dt = np.diff(times)
    if not np.all(dt > 0):
        raise ValueError(f"{name}存在时间回退或同一时刻的冲突测量")
    # 固定宽松门槛与本循环采样间隔相结合，不使用未来循环拟合阈值。
    limit = max(args.max_sample_gap, args.sample_gap_ratio * float(np.median(dt)))
    max_gap = float(dt.max())
    sparse = max_gap > limit
    # 恒压阶段仅用首末时间计算 HI3，不在间隔内做积分或求导。
    # CALCE 的该阶段可随电流变化稀疏记录，长间隔本身不能证明循环残缺。
    if sparse and not duration_only:
        raise ValueError(f"{name}采样缺口过大：{dt.max():.3f}s > {limit:.3f}s")
    return {"sparse_sampling": sparse, "max_gap_s": max_gap, "gap_limit_s": limit}

def diagnose_discharge(discharge, args):
    time = discharge["time"].to_numpy(float)
    voltage = discharge["voltage"].to_numpy(float)
    result = discharge_diagnostics(
        time, voltage, spike_threshold=args.voltage_spike_threshold,
        return_tolerance=args.spike_return_tolerance, min_interval=args.min_sample_interval,
        short_interval_ratio=args.short_interval_ratio, slope_warning=args.slope_warning_threshold)
    k = result["hi8_peak_index"]
    result.update({
        "hi8_source_start": str(discharge["source"].iloc[k]),
        "hi8_source_end": str(discharge["source"].iloc[k + 1]),
        "hi8_source_row_start": int(discharge["source_row"].iloc[k]),
        "hi8_source_row_end": int(discharge["source_row"].iloc[k + 1]),
    })
    return result

def crossing_time(time, voltage, threshold):
    """首次向下穿越阈值的线性插值时刻；未覆盖阈值时返回 NaN。"""
    if len(time) < 2 or voltage[0] < threshold:
        return np.nan
    hits = np.flatnonzero((voltage[:-1] >= threshold) & (voltage[1:] <= threshold))
    if not len(hits):
        return np.nan
    k = hits[0]
    dv = voltage[k + 1] - voltage[k]
    if abs(dv) < 1e-12:
        return float(time[k])
    return float(time[k] + (threshold - voltage[k]) / dv * (time[k + 1] - time[k]))

def ic_features(cc, voltage_step):
    """CC 电流积分得到 Q，等电压重采样后求 dQ/dV，再 SG(15,3) 平滑。"""
    time = cc["time"].to_numpy(float)
    voltage = cc["voltage"].to_numpy(float)
    charge = cumulative_trapezoid(cc["current"].to_numpy(float), time, initial=0) / 3600
    # 使用因果单调包络处理电压抖动；不通过时间排序电压打乱 Q 的先后关系。
    voltage = np.maximum.accumulate(voltage)
    unique, inverse = np.unique(voltage, return_inverse=True)
    last = np.full(len(unique), -1, dtype=int)
    np.maximum.at(last, inverse, np.arange(len(voltage)))
    q = charge[last]
    if len(unique) < 5 or unique[-1] - unique[0] < 4 * voltage_step:
        return (np.nan,) * 3
    grid = np.arange(unique[0], unique[-1] + 1e-10, voltage_step)
    if len(grid) < 5:
        return (np.nan,) * 3
    dq_dv = np.gradient(np.interp(grid, unique, q), grid)
    window = min(15, len(grid) if len(grid) % 2 else len(grid) - 1)
    smooth = savgol_filter(dq_dv, window_length=window, polyorder=3)
    smooth = np.maximum(smooth, 0)
    peak = int(np.argmax(smooth))
    return float(smooth[peak]), float(grid[peak]), trapz(smooth, grid)

def extract_cycle(cycle, args):
    for step, label in ((args.cc_step, "恒流充电"), (args.cv_step, "恒压充电"),
                        (args.discharge_step, "放电")):
        if cycle.loc[cycle["step"].eq(step), "stage_id"].nunique() > 1:
            raise ValueError(f"{label}包含多个不连续步骤片段，无法确定一个完整阶段")
    cc = select_stage(cycle, args.cc_step, 1, args.current_threshold)
    cv = select_stage(cycle, args.cv_step, 1, args.current_threshold)
    discharge = select_stage(cycle, args.discharge_step, -1, args.current_threshold)
    if min(len(cc), len(cv), len(discharge)) < 3:
        steps = sorted(cycle["step"].unique().tolist())
        raise ValueError(f"CC/CV/放电采样不足；实际步骤={steps}")
    for stage, name in ((cc, "恒流充电"), (discharge, "放电")):
        check_stage(stage, name, args)
    cv_sampling = check_stage(cv, "恒压充电", args, duration_only=True)
    if not (cc["time"].iloc[-1] <= cv["time"].iloc[0]
            and cv["time"].iloc[-1] <= discharge["time"].iloc[0]):
        raise ValueError("恒流充电、恒压充电、放电的时间顺序异常")
    if cc["voltage"].max() < args.charge_voltage - args.charge_voltage_tolerance:
        raise ValueError("恒流充电未到达设定的充电截止电压附近")
    if cv["current"].iloc[-1] > args.cv_end_current + args.cv_current_tolerance:
        raise ValueError("恒压充电未降至设定的截止电流附近")
    tc, vc = cc["time"].to_numpy(float), cc["voltage"].to_numpy(float)
    td, vd = discharge["time"].to_numpy(float), discharge["voltage"].to_numpy(float)
    current = discharge["current"].to_numpy(float)
    dt = np.diff(td)
    if not np.all(dt > 0):
        raise ValueError("放电时间必须严格递增")
    capacity = trapz(np.abs(current), td) / 3600.0
    if not np.isfinite(capacity) or capacity <= 0:
        raise ValueError("放电容量无效")
    if vd[-1] > args.cutoff_voltage + args.cutoff_tolerance:
        raise ValueError(f"未完成放电，末端电压 {vd[-1]:.3f}V 高于截止阈值")
    cutoff = crossing_time(td, vd, args.cutoff_voltage)
    # 最后采样可能停在截止值略上方；只允许显式容差内使用末端时刻。
    if not np.isfinite(cutoff) and abs(vd[-1] - args.cutoff_voltage) <= args.cutoff_tolerance:
        cutoff = float(td[-1])
    ic_peak, ic_voltage, ic_area = ic_features(cc, args.ic_voltage_step)
    resistance = discharge.loc[discharge["resistance"] > 0, "resistance"]
    diagnostic = diagnose_discharge(discharge, args)
    result = {
        "source_file": "|".join(cycle["source"].unique()),
        "source_cycle": int(cycle["cycle"].iloc[0]),
        "capacity_ah": capacity,
        "SOH": capacity / args.rated_capacity,
        "HI1": float(tc[-1] - tc[0]),
        "HI2": trapz(vc, tc),
        "HI3": float(cv["time"].iloc[-1] - cv["time"].iloc[0]),
        "HI4": ic_peak,
        "HI5": ic_voltage,
        "HI6": ic_area,
        "HI7": cutoff - td[0],
        # 核心修改：全放电段全部相邻有效采样点，而非前 N 秒或前 N 个点。
        # “最大变化斜率”取绝对值最大值，避免 max(dV/dt) 选中最平缓的下降。
        "HI8": diagnostic["HI8"],
        "HI9": crossing_time(td, vd, 3.4) - crossing_time(td, vd, 3.8),
        "HI10": float(resistance.mean()) if len(resistance) else np.nan,
        "cv_sparse_sampling": cv_sampling["sparse_sampling"],
        "cv_max_sample_gap_s": cv_sampling["max_gap_s"],
        "cv_sample_gap_limit_s": cv_sampling["gap_limit_s"],
        **diagnostic,
    }
    return result

def extract_features(raw, args, output):
    records, rejected, quality, removed_tables, resistance_tables = [], [], [], [], []
    excluded = set(args.exclude_cycles)
    if raw.empty:
        raise ValueError("没有可用原始采样。")
    unknown_exclusions = excluded - set(raw["cycle_id"].unique())
    if unknown_exclusions:
        raise ValueError(f"人工排除的循环编号不存在：{sorted(unknown_exclusions)}")
    groups = raw.groupby("cycle_id", sort=False)
    with progress(groups, "提取健康因子", total=groups.ngroups, unit="循环") as cycles:
        for cycle_id, cycle in cycles:
            source_cycle = cycle["cycle"].iloc[0]
            source_cycle = int(source_cycle) if pd.notna(source_cycle) else None
            cleaned, removed, resistance_issues, info = clean_cycle_samples(cycle, args)
            removed_tables.append(removed)
            resistance_tables.append(resistance_issues)
            metadata = {"cycle": int(cycle_id), "source_file": "|".join(cycle["source"].unique()),
                        "source_cycle": source_cycle}
            try:
                if int(cycle_id) in excluded:
                    raise ValueError("manual_exclusion_after_review")
                if info["invalid_fraction"] > args.max_invalid_fraction:
                    raise ValueError(f"无效采样比例 {info['invalid_fraction']:.1%} 超过上限")
                if info["invalid_stage_endpoints"]:
                    raise ValueError("阶段起点或终点采样无效，删除后无法确认完整容量")
                row = extract_cycle(cleaned, args)
                row["cycle"] = int(cycle_id)
                row["sample_quality_review_needed"] = bool(info["invalid_samples"]
                                                            or info["invalid_resistance_samples"])
                row["removed_samples"] = info["removed_samples"]
                records.append(row)
                quality.append({**metadata, **info, "status": "accepted", "reason": "",
                                "cv_sparse_sampling": row["cv_sparse_sampling"],
                                "cv_max_sample_gap_s": row["cv_max_sample_gap_s"],
                                "cv_sample_gap_limit_s": row["cv_sample_gap_limit_s"],
                                "hi8_review_needed": row["hi8_review_needed"]})
            except ValueError as exc:
                rejected.append({**metadata, "reason": str(exc)})
                quality.append({**metadata, **info, "status": "rejected", "reason": str(exc),
                                "hi8_review_needed": False})
            cycles.set_postfix(valid=len(records), rejected=len(rejected), refresh=False)
    pd.DataFrame(rejected, columns=["cycle", "source_file", "source_cycle", "reason"]).to_csv(
        output / "rejected_cycles.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(quality).to_csv(output / "cycle_quality.csv", index=False, encoding="utf-8-sig")
    pd.concat(removed_tables, ignore_index=True).to_csv(
        output / "removed_samples.csv", index=False, encoding="utf-8-sig")
    pd.concat(resistance_tables, ignore_index=True).to_csv(
        output / "resistance_issues.csv", index=False, encoding="utf-8-sig")
    cleaning_report = {
        "policy": "删除明确坏采样；容量和疑似电压尖峰仅标记，不自动平滑或替换",
        "cv_sampling_policy": "恒压阶段仅计算首末时长，长采样间隔记录但不据此排除；仍检查时间顺序和充电截止条件",
        "raw_samples": len(raw), "accepted_cycles": len(records), "rejected_cycles": len(rejected),
        "removed_samples": sum(q["removed_samples"] for q in quality),
        "invalid_samples": sum(q["invalid_samples"] for q in quality),
        "duplicate_samples": sum(q["duplicate_samples"] for q in quality),
        "invalid_resistance_samples": sum(q["invalid_resistance_samples"] for q in quality),
        "hampel_window": args.hampel_window, "hampel_n_sigma": args.hampel_n_sigma,
        "thresholds": {name: getattr(args, name) for name in
                       ("voltage_min", "voltage_max", "max_abs_current", "max_resistance",
                        "max_invalid_fraction", "max_sample_gap", "sample_gap_ratio",
                        "voltage_spike_threshold", "spike_return_tolerance", "short_interval_ratio",
                        "min_sample_interval", "slope_warning_threshold", "capacity_mad_epsilon",
                        "charge_voltage", "charge_voltage_tolerance", "cv_end_current",
                        "cv_current_tolerance")},
    }
    (output / "cleaning_report.json").write_text(
        json.dumps(cleaning_report, ensure_ascii=False, indent=2), encoding="utf-8")
    if not records:
        raise ValueError("没有完整充放电循环。请检查 rejected_cycles.csv，"
                         "以及 --cc-step / --cv-step / --discharge-step。")
    features = pd.DataFrame(records).sort_values("cycle").reset_index(drop=True)
    # 容量异常检测前保留一份同值列，便于核实“只标记”的处理方式。
    features["capacity_ah_before_hampel"] = features["capacity_ah"]
    flags = pd.DataFrame(hampel_capacity(features["capacity_ah"].to_numpy(),
                                        window=args.hampel_window, n_sigma=args.hampel_n_sigma,
                                        mad_epsilon=args.capacity_mad_epsilon))
    features = pd.concat([features, flags], axis=1)
    features["review_needed"] = (features["capacity_hampel_flag"] | features["hi8_review_needed"]
                                  | features["sample_quality_review_needed"])
    features.to_csv(output / "health_factors.csv", index=False, encoding="utf-8-sig")
    features[["cycle", "source_file", "source_cycle", "capacity_ah", "capacity_ah_before_hampel", "SOH",
              *flags.columns, "sample_quality_review_needed", "hi8_review_needed", "review_needed"]].to_csv(
        output / "capacity_review.csv", index=False, encoding="utf-8-sig")
    diagnostic_cols = [key for key in features.columns if key.startswith("hi8_")]
    features[["cycle", "source_file", "source_cycle", "HI8", "voltage_spike_count",
              *diagnostic_cols]].to_csv(output / "hi8_diagnostics.csv", index=False, encoding="utf-8-sig")
    cleaning_report.update(capacity_hampel_flags=int(features["capacity_hampel_flag"].sum()),
                           cv_sparse_sampling_cycles=int(features["cv_sparse_sampling"].sum()),
                           capacity_increases=int(features["capacity_increase"].sum()),
                           hi8_review_cycles=int(features["hi8_review_needed"].sum()),
                           review_cycles=int(features["review_needed"].sum()))
    (output / "cleaning_report.json").write_text(
        json.dumps(cleaning_report, ensure_ascii=False, indent=2), encoding="utf-8")
    LOGGER.info("有效循环 %d，排除循环 %d；缺失因子会在训练时仅用过去值填补。",
                len(features), len(rejected))
    LOGGER.info("恒压稀疏采样 %d 个循环：保留首末时长，采样间隔已记录。",
                cleaning_report["cv_sparse_sampling_cycles"])
    LOGGER.info("容量标记 %d 个，H8 待检查 %d 个；这些标记不会自动删除或替换容量。",
                cleaning_report["capacity_hampel_flags"], cleaning_report["hi8_review_cycles"])
    save_quality_figures(features, output, battery=getattr(args, "battery", "CS2_37"))
    return features

def save_quality_figures(features, output, battery="CS2_37"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(11, 7), constrained_layout=True)
    cycles = features["cycle"]
    axes[0].plot(cycles, features["capacity_ah"], lw=1, color="black", label="Capacity (retained)")
    flagged = features["capacity_hampel_flag"]
    axes[0].scatter(cycles[flagged], features.loc[flagged, "capacity_ah"],
                    s=25, facecolors="none", edgecolors="red", label="Hampel: review only")
    axes[0].set(xlabel="Cycle", ylabel="Capacity (Ah)", title=battery)
    axes[0].legend()
    axes[1].plot(cycles, features["HI8"], lw=1, label="Whole-discharge max |dV/dt|")
    flagged = features["hi8_review_needed"]
    axes[1].scatter(cycles[flagged], features.loc[flagged, "HI8"],
                    s=25, facecolors="none", edgecolors="red", label="H8: review only")
    axes[1].set(xlabel="Cycle", ylabel="H8 (V/s)")
    axes[1].legend()
    fig.savefig(output / "quality_review.png", dpi=200)
    plt.close(fig)
    fig, axes = plt.subplots(5, 2, figsize=(12, 13), constrained_layout=True)
    fig.suptitle(battery)
    for axis, name in zip(axes.flat, FEATURES):
        axis.plot(cycles, features[name], lw=0.8)
        axis.set(xlabel="Cycle", ylabel=name, title=name)
    fig.savefig(output / "health_factors.png", dpi=200)
    plt.close(fig)

class TrainOnlyPreprocessor:
    """前向填充 + 训练中位数 + 训练集标准化；不向未来回填或双向插值。"""

    def fit_transform(self, frame, train_end):
        data = frame[FEATURES + ["SOH"]].replace([np.inf, -np.inf], np.nan)
        training = data.iloc[:train_end]
        missing = training.columns[training.isna().all()].tolist()
        if missing:
            raise ValueError(f"训练段以下变量完全缺失，不能编造因子：{missing}。"
                             "请检查原始内阻列、充电步骤和阈值覆盖范围。")
        self.fill = training.median().to_numpy(float)
        # ffill 不使用未来信息；开头缺失只用训练集统计量。
        filled = data.ffill().fillna(pd.Series(self.fill, index=data.columns))
        self.mean = filled.iloc[:train_end].mean().to_numpy(float)
        self.std = filled.iloc[:train_end].std(ddof=0).to_numpy(float)
        self.std[self.std < 1e-8] = 1.0
        return ((filled.to_numpy(float) - self.mean) / self.std).astype(np.float32)

    def state(self):
        return {"columns": FEATURES + ["SOH"], "fill": self.fill.tolist(),
                "mean": self.mean.tolist(), "std": self.std.tolist()}

def make_config(args):
    # TimeBridge 原始实现中 seq_len 必须被 period 整除；stable_len 作用于 patch 序列。
    return SimpleNamespace(
        revin=True, enc_in=11, seq_len=args.seq_len, pred_len=1,
        period=args.period, num_p=args.num_p, d_model=args.d_model,
        d_ff=args.d_ff, n_heads=args.n_heads, dropout=args.dropout,
        attn_dropout=args.dropout, activation="gelu", stable_len=args.stable_len,
        ia_layers=args.ia_layers, pd_layers=1, ca_layers=args.ca_layers,
    )





FIXED_SETTINGS = {
    "sheet": None, "rated_capacity": 1.1,
    "cc_step": 2, "cv_step": 4, "discharge_step": 7,
    "current_threshold": 0.01, "cutoff_voltage": 2.7, "cutoff_tolerance": 0.03,
    "ic_voltage_step": 0.005, "hampel_window": 5, "hampel_n_sigma": 3.0,
    "capacity_mad_epsilon": 1e-6, "exclude_cycles": [],
    "voltage_min": 0.0, "voltage_max": 5.0, "max_abs_current": 5.0,
    "max_resistance": 10.0, "max_invalid_fraction": 0.05,
    "max_sample_gap": 300.0, "sample_gap_ratio": 10.0,
    "charge_voltage": 4.2, "charge_voltage_tolerance": 0.05,
    "cv_end_current": 0.05, "cv_current_tolerance": 0.03,
    "voltage_spike_threshold": 0.15, "spike_return_tolerance": 0.03,
    "short_interval_ratio": 0.05, "min_sample_interval": 1e-6,
    "slope_warning_threshold": 0.05, "weight_decay": 0.0001,
    "epochs": 100, "patience": 15, "seed": 2026,
    "woa": False, "extract_only": False,
}


battery = SimpleNamespace(
    FEATURES=FEATURES,
    FIXED_SETTINGS=FIXED_SETTINGS,
    make_config=make_config,
    build_plain_timebridge=build_plain_timebridge,
    TrainOnlyPreprocessor=TrainOnlyPreprocessor,
    extract_features=extract_features,
    load_raw_data=load_raw_data,
)

LOG = logging.getLogger("cs2_37_grn_rate_horizon")
INPUT_COLUMNS = battery.FEATURES + ["SOH"]
SEARCH_START = {"seq_len": 32, "learning_rate": 0.0003, "d_model": 64,
                "dropout": 0.1, "batch_size": 32, "ia_layers": 2,
                "ca_layers": 1, "d_ff": 128, "n_heads": 4,
                "period": 4, "num_p": 4, "stable_len": 3}
SEARCH_SPACE = {
    "seq_len": [16, 32, 48, 64],
    "learning_rate": {"min": 1e-4, "max": 1e-3, "scale": "log10"},
    "d_model": [32, 64, 128], "dropout": {"min": 0.1, "max": 0.3},
    "batch_size": [16, 32, 64], "ia_layers": [1, 2, 3],
    "ca_layers": [1, 2], "d_ff": [64, 128, 256, 512],
    "n_heads": [2, 4, 8], "period": [2, 4, 8],
    "num_p": [2, 4, 8], "stable_len": [2, 3, 4, 6, 8],
}


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                               allow_nan=False), encoding="utf-8")


def split_points(n: int, largest_horizon: int) -> tuple[int, int, int]:
    search_end, train_end, test_start = int(n * .4), int(n * .6), int(n * .8)
    if search_end <= max(SEARCH_SPACE["seq_len"]) + largest_horizon:
        raise ValueError("CS2_37 has too few accepted rows for this direct horizon and search window")
    if min(train_end - search_end, test_start - train_end, n - test_start) < largest_horizon:
        raise ValueError("Each held-out block must contain at least one full forecast horizon")
    return search_end, train_end, test_start


def train_origins(train_end: int, history: int, horizon: int) -> np.ndarray:
    """Origins with both history and every target inside the training block."""
    return np.arange(history, train_end - horizon + 1, dtype=int)


def block_origins(start: int, end: int, horizon: int) -> np.ndarray:
    return np.arange(start, end, horizon, dtype=int)


def config_for(args, horizon: int, model_name: str) -> SimpleNamespace:
    config = battery.make_config(args)
    config.pred_len = horizon
    config.grn_delta = model_name == "TimeBridge-GRNDelta"
    return config


def build_model(model_name: str, config):
    return battery.build_plain_timebridge(config)


class BlockWindows(Dataset):
    def __init__(self, values: np.ndarray, origins: np.ndarray, history: int,
                 horizon: int):
        self.values, self.origins = values, origins
        self.history, self.horizon = history, horizon

    def __len__(self):
        return len(self.origins)

    def __getitem__(self, index):
        origin = int(self.origins[index])
        x = torch.from_numpy(self.values[origin-self.history:origin].copy())
        y = torch.from_numpy(self.values[origin:origin+self.horizon, -1].copy())
        return x, y


def metrics(truth, pred):
    truth, pred = np.asarray(truth, float), np.asarray(pred, float)
    error = pred - truth
    denominator = np.sum((truth - truth.mean()) ** 2)
    return {"MAE": float(np.mean(np.abs(error))),
            "RMSE": float(np.sqrt(np.mean(error ** 2))),
            "MAPE": float(np.mean(np.abs(error) / np.maximum(np.abs(truth), 1e-8))),
            "R2": float(1 - np.sum(error ** 2) / denominator) if denominator > 1e-12 else None}


def forecast_blocks(model, values, history, horizon, start, end, device):
    """Use only rows before each origin; each accepted target is scored once."""
    predictions, origins = [], []
    model.eval()
    with torch.no_grad():
        for origin in block_origins(start, end, horizon):
            x = torch.from_numpy(values[origin-history:origin].copy())
            forecast = model(x.unsqueeze(0).to(device), None, None, None)[0, :, -1]
            take = min(horizon, end-origin)
            predictions.extend(forecast[:take].cpu().numpy().tolist())
            origins.extend([int(origin)] * take)
    return np.asarray(predictions, dtype=float), np.asarray(origins, dtype=int)


def fit_model(frame: pd.DataFrame, model_name: str, args, *, train_end: int,
              val_end: int, horizon: int, max_epochs: int, patience: int,
              output: Path | None, test_end: int | None = None):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    preprocessor = battery.TrainOnlyPreprocessor()
    values = preprocessor.fit_transform(frame, train_end)
    origins = train_origins(train_end, args.seq_len, horizon)
    if len(origins) == 0 or val_end > len(frame) or val_end - train_end < horizon:
        raise ValueError("Not enough rows for the requested horizon")
    train = DataLoader(BlockWindows(values, origins, args.seq_len, horizon),
                       batch_size=args.batch_size, shuffle=True, num_workers=0,
                       generator=torch.Generator().manual_seed(args.seed))
    config = config_for(args, horizon, model_name)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    model = build_model(model_name, config).float().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  weight_decay=args.weight_decay)
    loss_fn = nn.MSELoss()
    best_loss, best_epoch, best_state, stale = float("inf"), 0, None, 0
    history = []
    for epoch in range(1, max_epochs + 1):
        model.train()
        train_sum, count = 0.0, 0
        for x, y in train:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(x, None, None, None)[:, :, -1]
            loss = loss_fn(pred, y)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_sum += loss.item() * len(x)
            count += len(x)
        model.eval()
        val_pred, _ = forecast_blocks(model, values, args.seq_len, horizon,
                                      train_end, val_end, device)
        val_true = values[train_end:val_end, -1]
        val_loss = float(np.mean((val_pred - val_true) ** 2))
        history.append({"epoch": epoch, "train_mse_scaled": train_sum/count,
                        "validation_mse_scaled": val_loss})
        if np.isfinite(val_loss) and val_loss < best_loss:
            best_loss, best_epoch, stale = val_loss, epoch, 0
            best_state = {key: tensor.detach().cpu().clone()
                          for key, tensor in model.state_dict().items()}
        else:
            stale += 1
        if epoch == 1 or epoch % 10 == 0 or stale >= patience:
            LOG.info("%s epoch=%d train=%.6f val=%.6f best_epoch=%d",
                     model_name, epoch, train_sum/count, val_loss, best_epoch)
        if stale >= patience:
            break
    if best_state is None:
        raise FloatingPointError("No finite validation model")
    if output is not None:
        model.load_state_dict(best_state)
        torch.save({"model_state_dict": best_state, "model_config": vars(config),
                    "preprocessing": preprocessor.state(), "best_epoch": best_epoch,
                    "train_end": train_end, "validation_end": val_end,
                    "horizon": horizon, "model_name": model_name,
                    "parameters": {key: getattr(args, key) for key in SEARCH_SPACE}},
                   output / "best_model.pt")
        pd.DataFrame(history).to_csv(output / "training_history.csv", index=False)
        if test_end is None or test_end <= val_end:
            raise ValueError("Final training requires a nonempty test block")
        pred_scaled, forecast_origins = forecast_blocks(
            model, values, args.seq_len, horizon, val_end, test_end, device)
        prediction = pred_scaled * preprocessor.std[-1] + preprocessor.mean[-1]
        if config.grn_delta:
            export_components(model, values, frame, args, horizon, val_end, test_end,
                              device, output, preprocessor)
        return {"validation_rmse": float(np.sqrt(best_loss)*preprocessor.std[-1]),
                "best_epoch": best_epoch,
                "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                "pred": prediction,
                "forecast_origins": forecast_origins}
    return {"validation_rmse": float(np.sqrt(best_loss)*preprocessor.std[-1]),
            "best_epoch": best_epoch}




def save_figure(fig, output, name):
    for extension in ("png", "pdf"):
        fig.savefig(output / f"{name}.{extension}", dpi=240,
                    bbox_inches="tight", facecolor="white")
    plt.close(fig)


def export_components(model, values, frame, args, horizon, start, end,
                      device, output, preprocessor):
    records = []
    target_std, target_mean = float(preprocessor.std[-1]), float(preprocessor.mean[-1])
    model.eval()
    with torch.no_grad():
        for origin in block_origins(start, end, horizon):
            x = torch.from_numpy(values[origin-args.seq_len:origin].copy()).unsqueeze(0).to(device)
            pred = model(x, None, None, None)[0, :, -1].cpu().numpy()
            components = model.last_components
            anchor = components["anchor"][0, :, -1].cpu().numpy()
            delta = components["delta"][0, :, -1].cpu().numpy()
            gates = components["gate"][0, :, 0].cpu().numpy()
            for offset in range(min(horizon, end-origin)):
                row = origin+offset
                records.append({"forecast_origin_row": int(origin),
                    "last_observed_cycle": int(frame.cycle.iloc[origin-1]),
                    "cycle": int(frame.cycle.iloc[row]), "horizon_step": offset+1,
                    "SOH_true": float(frame.SOH.iloc[row]),
                    "SOH_anchor": float(anchor[offset]*target_std+target_mean),
                    "raw_delta": float(delta[offset]*target_std),
                    "horizon_gate": float(gates[offset]),
                    "gated_delta": float(gates[offset]*delta[offset]*target_std),
                    "SOH_pred": float(pred[offset]*target_std+target_mean)})
    table = pd.DataFrame(records)
    table.to_csv(output/"forecast_components.csv", index=False, encoding="utf-8-sig")
    table.groupby("horizon_step").horizon_gate.agg(["mean", "std", "min", "max"]).to_csv(
        output/"horizon_gate_summary.csv", encoding="utf-8-sig")
    gates = table.pivot(index="last_observed_cycle", columns="horizon_step", values="horizon_gate")
    fig, ax = plt.subplots(figsize=(11, 5), constrained_layout=True)
    heat = ax.imshow(gates.to_numpy(), aspect="auto", origin="lower", vmin=0, vmax=1, cmap="viridis")
    ticks = np.unique(np.linspace(0, len(gates.columns)-1, min(8, len(gates.columns)), dtype=int))
    ax.set_xticks(ticks, [str(gates.columns[i]) for i in ticks])
    rows = np.unique(np.linspace(0, len(gates.index)-1, min(8, len(gates.index)), dtype=int))
    ax.set_yticks(rows, [str(gates.index[i]) for i in rows])
    ax.set(xlabel="Forecast step", ylabel="Last observed cycle", title=getattr(args, "battery", "CS2_37"))
    fig.colorbar(heat, ax=ax, label="SOH change gate")
    save_figure(fig, output, "horizon_gate_heatmap")


VARIANTS = {"TimeBridge-GRNDelta": "adaptive"}

def ablation_plots(frame, test_start, predictions, rows, output):
    names = list(predictions)
    colors = ["#59636D", "#2878B5", "#D79B00", "#16877F"]
    scores = {row["model"]: row for row in rows}
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for ax, metric in zip(axes.flat, ("MAE", "RMSE", "MAPE", "R2")):
        vals = [scores[name][metric] for name in names]
        bars = ax.bar(np.arange(len(names)), vals, color=colors[:len(names)], width=.6)
        ax.bar_label(bars, fmt="%.5f", padding=5, fontsize=9)
        ax.set_xticks(np.arange(len(names)), ["Original", "GRN gated SOH change"])
        ax.set_title("R²" if metric == "R2" else metric, loc="left")
        finite = [v for v in vals if v is not None and np.isfinite(v)]
        if finite:
            low, high = min(0., min(finite)), max(0., max(finite))
            span = max(high-low, .001)
            ax.set_ylim(low-(.12*span if low < 0 else 0), high+.22*span)
        ax.grid(axis="y", alpha=.15)
        ax.set_axisbelow(True)
    save_figure(fig, output, "grn_rate_horizon_performance_bars")
    grid = np.arange(int(frame.cycle.min()), int(frame.cycle.max())+1)
    measured = frame.set_index("cycle").SOH.reindex(grid)
    visual = measured.interpolate(method="index", limit_area="inside")
    pd.DataFrame({"cycle": grid, "SOH_measured": measured.to_numpy(),
                  "SOH_linear_for_plot": visual.to_numpy()}).to_csv(
                      output/"soh_plot_only.csv", index=False, encoding="utf-8-sig")
    cycles = frame.cycle.iloc[test_start:].to_numpy(int)
    for zoom, file in ((False, "full_life_predictions"), (True, "test_predictions")):
        fig, ax = plt.subplots(figsize=(12, 5.8), constrained_layout=True)
        selected_grid = grid[grid >= cycles[0]] if zoom else grid
        ax.plot(selected_grid, visual.loc[selected_grid], color="black", lw=1.3, label="实际值")
        for name, color in zip(names, colors):
            ax.plot(cycles, predictions[name], ls="--", lw=1.2, color=color, label=name)
        ax.set(title="CS2_37", xlabel="Cycle", ylabel="SOH")
        ax.legend(frameon=False, fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
        save_figure(fig, output, file)


def run_horizon(cli, horizon, output, params, original_args):
    reference = cli.reference_root
    if not cli.data_dir.is_dir():
        raise FileNotFoundError(f"Data directory missing: {cli.data_dir}")
    if cli.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    args = SimpleNamespace(**{**FIXED_SETTINGS, **original_args, **params,
        "data_dir": str(cli.data_dir), "output_dir": str(output),
        "device": cli.device, "battery": "CS2_37"})
    frame = extract_features(load_raw_data(cli.data_dir, args.sheet), args, output)
    saved_frame = pd.read_csv(reference/"health_factors.csv")
    cols = ["cycle"]+FEATURES+["SOH"]
    if len(frame) != len(saved_frame) or not np.allclose(
            frame[cols].to_numpy(float), saved_frame[cols].to_numpy(float),
            rtol=1e-8, atol=1e-10, equal_nan=True):
        raise ValueError("Current cleaned data differs from historical reference; cannot treat this as a fixed-data ablation")
    _, train_end, test_start = split_points(len(frame), horizon)
    cycles = frame.cycle.iloc[test_start:].to_numpy(int)
    truth = frame.SOH.iloc[test_start:].to_numpy(float)
    expected_origins = np.repeat(np.arange(test_start, len(frame), horizon), horizon)[:len(truth)]
    predictions, rows = {}, []
    write_json(output/"run_config.json", {
        "reference_root": str(reference), "parameter_horizon": cli.parameter_horizon,
        "horizon": horizon, "shared_parameters": params,
        "shared_training_settings": {"seed": args.seed, "epochs": args.epochs,
                                     "patience": args.patience, "weight_decay": args.weight_decay},
        "variants_to_train": ["TimeBridge-Original", *VARIANTS],
        "original_retrained": True,
        "hyperparameter_search": "none: use one saved DBO parameter set for all models",
        "model_design": {
            "formula": "last_observed_SOH + gate(TimeBridge_feature,state,h)*predicted_delta",
            "trend_forecast": False, "rate_selector": False,
            "delta_definition": "future SOH minus latest observed SOH; no cumulative sum",
            "slope_usage": "historical gate context only; not extrapolated",
            "gate_method": "TFT-style contextual GRN then scalar Sigmoid",
            "main_input": "patch-pooled SOH encoder feature + projected (h/H,h/L)",
            "context": "historical degradation state; no future values",
            "GRN": "ELU input/context -> Linear -> Dropout -> GLU -> Add skip -> LayerNorm(32)",
            "gate_readout": "Linear(32,1) -> Sigmoid; zero readout initialization",
            "reference": "Temporal Fusion Transformers, arXiv:1912.09363; adapted component only",
            "slope_windows": "unique(min(8,L),min(16,L),min(32,L)); per accepted record",
            "state": "historical feature level/variability/change and SOH slope indicators",
            "initial_gate": 0.5,
            "initial_delta_head": "zero weights; initial forecast repeats latest observation",
            "gate_axes": "sample and forecast step; one weight shared across channels",
            "CA_gate": False, "multi_scale_patch": False,
            "interpretation": "learned historical-state/horizon-conditioned SOH changes; no physical or causal identification"},
        "data_split": {"train": 0.6, "validation": 0.2, "test": 0.2},
        "selection": "validation-only early stopping; test never selects epoch"})
    for name in ("TimeBridge-Original", *VARIANTS):
        model_folder = output/name
        model_folder.mkdir()
        model_params = {**params, "grn_delta": name in VARIANTS}
        if name in VARIANTS:
            model_params.update(state_hidden=32, grn_hidden=32,
                                grn_dropout=args.dropout, gate_range=[0, 1], initial_gate=0.5,
                                gate_method="conditional GRN + scalar Sigmoid",
                                slope_windows=sorted({min(w, args.seq_len) for w in (8, 16, 32)}))
        write_json(model_folder/"parameters.json", model_params)
        LOG.info("Training %s for %d steps with shared hyperparameters", name, horizon)
        result = fit_model(frame, name, args, train_end=train_end, val_end=test_start,
            test_end=len(frame), horizon=horizon, max_epochs=args.epochs,
            patience=args.patience, output=model_folder)
        prediction = np.asarray(result.pop("pred"), float)
        origins = np.asarray(result.pop("forecast_origins"), int)
        if not np.array_equal(origins, expected_origins):
            raise RuntimeError("Prediction blocks differ across variants")
        predictions[name] = prediction
        row = {"model": name, "horizon": horizon, "source": "new_training", "test_points": len(truth),
               **metrics(truth, prediction), **result}
        rows.append(row)
        table = pd.DataFrame({"cycle": cycles, "SOH_true": truth, "SOH_pred": prediction,
            "forecast_origin_row": origins,
            "last_observed_cycle": frame.cycle.to_numpy(int)[origins-1],
            "horizon_step": np.arange(test_start, len(frame))-origins+1})
        table.to_csv(model_folder/"test_predictions.csv", index=False, encoding="utf-8-sig")
        step_rows = []
        for step, subset in table.groupby("horizon_step"):
            step_rows.append({"horizon_step": int(step), "test_points": len(subset),
                **metrics(subset.SOH_true, subset.SOH_pred),
                "mean_bias": float((subset.SOH_pred-subset.SOH_true).mean())})
        pd.DataFrame(step_rows).to_csv(model_folder/"metrics_by_lead.csv", index=False, encoding="utf-8-sig")
        write_json(model_folder/"metrics.json", row)
        pd.DataFrame(rows).to_csv(output/"model_comparison.csv", index=False, encoding="utf-8-sig")
    ablation_plots(frame, test_start, predictions, rows, output)
    LOG.info("Completed %d-step GRN delta comparison: %s", horizon, output)
    return rows, cycles, truth


def horizon_overview(rows, output):
    table = pd.DataFrame(rows)
    horizons = sorted(table.horizon.unique().tolist())
    models = ("TimeBridge-Original", "TimeBridge-GRNDelta")
    labels = ("Original TimeBridge", "GRN gated SOH change")
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8), constrained_layout=True)
    centers = np.arange(len(horizons))
    width = .34
    for ax, metric in zip(axes.flat, ("MAE", "RMSE", "MAPE", "R2")):
        finite_values = []
        for i, (model, label, color) in enumerate(zip(models, labels, ("#59636D", "#2878B5"))):
            subset = table[table.model.eq(model)].set_index("horizon")
            vals = [float(subset.loc[h, metric]) if pd.notna(subset.loc[h, metric])
                    else np.nan for h in horizons]
            finite_values.extend(v for v in vals if np.isfinite(v))
            bars = ax.bar(centers+(i-.5)*width, vals, width=width, color=color, label=label)
            ax.bar_label(bars, labels=[f"{v:.5f}" if np.isfinite(v) else "N/A"
                                      for v in vals], padding=4, fontsize=9)
        ax.set_xticks(centers, [str(h) for h in horizons])
        ax.set_xlabel("Forecast steps")
        ax.set_title("R²" if metric == "R2" else metric, loc="left")
        if finite_values:
            low, high = min(0., min(finite_values)), max(0., max(finite_values))
            span = max(high-low, .001)
            ax.set_ylim(low-(.12*span if low < 0 else 0), high+.23*span)
        ax.grid(axis="y", alpha=.16)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes.flat[0].legend(frameon=False, fontsize=9)
    save_figure(fig, output, "all_horizons_performance_bars")
    cells = []
    for h in horizons:
        for model, label in zip(models, labels):
            row = table[table.horizon.eq(h) & table.model.eq(model)].iloc[0]
            cells.append([h, label]+[f"{float(row[key]):.6f}" if pd.notna(row[key])
                                       else "N/A" for key in ("MAE", "RMSE", "MAPE", "R2")])
    fig, ax = plt.subplots(figsize=(12, max(3., len(cells)*.5+1)))
    ax.axis("off")
    grid = ax.table(cellText=cells, colLabels=["Steps", "Model", "MAE", "RMSE", "MAPE", "R²"],
                     cellLoc="center", loc="center", colWidths=[.08,.28,.16,.16,.16,.16])
    grid.auto_set_font_size(False)
    grid.set_fontsize(10)
    grid.scale(1, 1.9)
    for (r,c),cell in grid.get_celld().items():
        cell.set_edgecolor("#DCE3EB")
        if r == 0:
            cell.set_facecolor("#E2ECF5")
            cell.set_text_props(weight="bold")
        elif ((r-1)//2)%2 == 0:
            cell.set_facecolor("#F3F7FB")
    save_figure(fig, output, "all_horizons_metrics_table")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, default=Path("legacy-source-not-bundled"))
    parser.add_argument("--parameter-horizon", type=int, choices=(16, 32, 64),
                        default=32, help="Use this horizon's saved DBO parameters for all selected models")
    parser.add_argument("--data-dir", type=Path,
                        default=Path("legacy-source-not-bundled"))
    parser.add_argument("--output-root", type=Path, default=Path("legacy-source-not-bundled"))
    parser.add_argument("--horizons", type=int, nargs="+", choices=(8,16,32,64,128), default=[8,16,32,64,128])
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    cli = parser.parse_args()
    if len(set(cli.horizons)) != len(cli.horizons):
        parser.error("Repeated horizons are not allowed")
    if not cli.data_dir.is_dir():
        parser.error(f"Data directory missing: {cli.data_dir}")
    if cli.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    parameter_file = (cli.reference_root/f"horizon_{cli.parameter_horizon:02d}"
                      /"TimeBridge"/"selected_parameters.json")
    required = [cli.reference_root/"health_factors.csv",
                cli.reference_root/"run_config.json", parameter_file]
    for path in required:
        if not path.is_file():
            parser.error(f"Historical reference file missing: {path}")
    saved_config = json.loads((cli.reference_root/"run_config.json").read_text(encoding="utf-8"))
    original_args = saved_config["arguments"]
    params = json.loads(parameter_file.read_text(encoding="utf-8"))
    if set(params) != set(SEARCH_SPACE):
        parser.error(f"Expected these 12 saved parameters: {', '.join(SEARCH_SPACE)}")
    output = cli.output_root/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(output/"run.log", encoding="utf-8")])
    torch.set_num_threads(2)
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    write_json(output/"run_config.json", {
        "dataset": "CS2_37", "horizons": cli.horizons,
        "reference_root": str(cli.reference_root),
        "parameter_source": str(parameter_file), "shared_parameters": params,
        "parameter_policy": "all models and horizons use one saved DBO parameter set; pred_len equals horizon",
        "original_models_retrained": True, "new_hyperparameter_search": False,
        "training": "original and GRN delta models trained from scratch for each horizon",
        "model_design": "latest observed SOH + contextual GRN gated future SOH change",
        "trend_forecast": False, "rate_selector": False,
        "gate_inputs": "SOH encoder feature, historical degradation state, (h/H,h/L)",
        "grn_hidden": 32, "grn_dropout": "same as shared TimeBridge dropout",
        "reference": "TFT arXiv:1912.09363; GRN adapted, not the complete TFT model",
        "initial_gate": 0.5, "initial_delta": 0,
        "data_split": {"train": 0.6, "validation": 0.2, "test": 0.2},
        "selection": "validation-only early stopping",
        "evaluation": "H accepted records per forecast block; observed history updated between blocks",
        "cross_horizon_note": "same measured target cycles and hyperparameters; output length and history update frequency differ",
        "interpolation": "SOH for plotting only, not model inputs or metric labels"})
    status = {str(h): "pending" for h in cli.horizons}
    write_json(output/"run_status.json", status)
    all_rows, common_cycles, common_truth = [], None, None
    for horizon in cli.horizons:
        folder = output/f"horizon_{horizon:02d}"
        folder.mkdir()
        status[str(horizon)] = "running"
        write_json(output/"run_status.json", status)
        try:
            rows, cycles, truth = run_horizon(cli, horizon, folder, params, original_args)
            if common_cycles is None:
                common_cycles, common_truth = cycles.copy(), truth.copy()
            elif not np.array_equal(cycles, common_cycles) or not np.allclose(truth, common_truth, rtol=0, atol=1e-10):
                raise ValueError("Different horizons have different measured test targets")
            all_rows.extend(rows)
            pd.DataFrame(all_rows).to_csv(output/"all_horizons_comparison.csv", index=False, encoding="utf-8-sig")
            horizon_overview(all_rows, output)
            status[str(horizon)] = "complete"
        except Exception as exc:
            status[str(horizon)] = {"error": str(exc)}
            LOG.exception("Horizon %d failed", horizon)
            raise
        finally:
            write_json(output/"run_status.json", status)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    LOG.info("All GRN delta comparisons saved: %s", output)


if __name__ == "__main__":
    main()
