"""CALCE CS2 四组数据：七模型滚动单步预测，无 DBO 或其他超参数搜索。

运行：python legacy_rolling_models.py
数据默认：legacy-source-not-bundled/data/CS2_35、CS2_36、CS2_37、CS2_38
模型：LSTM、TCN、Transformer、TCN-Transformer、Ridge、XGBoost、BiLSTM。
各电池各模型独立训练，共 28 组。历史长度默认 16，预测长度固定 1。

输入仅为目标循环前 L 个真实历史循环的 10 项健康因子和 SOH，共 11 通道；
不输入目标循环的因子或 SOH，不把预测值递归反馈给下一次输入。
有效循环按时间顺序分为 60/20/20，先划分，再按目标位置生成窗口。
输入及目标的物理循环编号必须连续；七模型使用完全相同的训练/验证/测试目标。
填补和标准化统计量只在训练段拟合；神经网络和 XGBoost 用验证段早停。
Ridge 使用固定 alpha，所有模型均不搜索超参数。固定配置属于初始基准配置。

输出：实测测试点的 MAE、RMSE、MAPE（比值）、R²；无上一循环基线。
默认 delta 模式：七模型统一预测 SOH[t]-SOH[t-1]，再加已知上一循环真实 SOH。
这可减轻直接回归 SOH 绝对值时的跨衰退阶段外推问题，需重新训练评价效果。
--target-mode absolute 可复现原版本的绝对 SOH 回归任务。
全寿命 SOH 绘图时才线性补内部缺口，实测标签和模型输入不受影响；
预测窗口缺失处保留空白，不伪造预测点。
单文件已包含全部清洗、因子、模型、训练及绘图定义，无其他本地脚本依赖。
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import random
import re
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import cumulative_trapezoid
from scipy.signal import savgol_filter
from tqdm.auto import tqdm
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.linear_model import Ridge
import joblib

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

DATASETS = ("CS2_35", "CS2_36", "CS2_37", "CS2_38")
MODELS = ("LSTM", "TCN", "Transformer", "TCN-Transformer", "Ridge", "XGBoost", "BiLSTM")
COLORS = dict(zip(MODELS, ("#2878B5", "#9AC9DB", "#F8AC8C", "#C82423",
                           "#8E6CBA", "#16877F", "#D79B00")))
LOG = logging.getLogger("seven_models")


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                               allow_nan=False), encoding="utf-8")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_windows(frame, history, target_mode="delta"):
    """The exact same target rows and physical-continuity rule for every model."""
    n = len(frame)
    train_end, val_end = int(n*.6), int(n*.8)
    cycles = frame.cycle.to_numpy(int)
    if frame.cycle.duplicated().any() or np.any(np.diff(cycles) <= 0):
        raise ValueError("Cycle IDs must be unique and strictly increasing")
    if not np.isfinite(frame.SOH.to_numpy(float)).all():
        raise ValueError("SOH targets must be measured and finite")
    preprocessor = TrainOnlyPreprocessor()
    values = preprocessor.fit_transform(frame, train_end)
    targets = np.array([t for t in range(history, n)
                        if np.all(np.diff(cycles[t-history:t+1]) == 1)], dtype=int)
    splits = {"train": targets[targets < train_end],
              "validation": targets[(targets >= train_end) & (targets < val_end)],
              "test": targets[targets >= val_end]}
    if any(len(indices) < 2 for indices in splits.values()):
        raise ValueError(f"Too few continuous windows for history={history}: "
                         f"{ {key: len(value) for key, value in splits.items()} }")
    windows = {}
    for split, indices in splits.items():
        anchors = values[indices-1, -1].astype(np.float32)
        absolute = values[indices, -1].astype(np.float32)
        windows[split] = {
            "x": np.stack([values[t-history:t] for t in indices]).astype(np.float32),
            "y": absolute-anchors if target_mode == "delta" else absolute,
            "anchor_scaled": anchors, "indices": indices,
        }
    return windows, preprocessor, train_end, val_end


def restore_soh(prediction, split_window, preprocessor, target_mode):
    prediction = np.asarray(prediction, dtype=float)
    if prediction.ndim != 1 or len(prediction) != len(split_window["indices"]):
        raise ValueError("Model must produce one scalar per target window")
    if target_mode == "delta":
        prediction = prediction+split_window["anchor_scaled"]
    return prediction*preprocessor.std[-1]+preprocessor.mean[-1]


def calculate_metrics(truth, prediction):
    truth = np.asarray(truth, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    if truth.ndim != 1 or prediction.ndim != 1 or len(truth) != len(prediction) or not np.isfinite(prediction).all():
        raise ValueError("Invalid prediction shape or nonfinite prediction")
    error = prediction-truth
    total = float(np.sum((truth-truth.mean())**2))
    return {"MAE": float(np.mean(np.abs(error))),
            "RMSE": float(np.sqrt(np.mean(error**2))),
            "MAPE": float(np.mean(np.abs(error)/np.maximum(np.abs(truth), 1e-8))),
            "R2": float(1-np.sum(error**2)/total) if total > 1e-12 else None}


class CausalConv1d(nn.Module):
    def __init__(self, input_channels, output_channels, kernel_size, dilation):
        super().__init__()
        self.left_padding = (kernel_size-1)*dilation
        self.conv = nn.Conv1d(input_channels, output_channels, kernel_size,
                              dilation=dilation)

    def forward(self, x):
        return self.conv(F.pad(x, (self.left_padding, 0)))


class TemporalBlock(nn.Module):
    def __init__(self, input_channels, hidden, dilation, dropout):
        super().__init__()
        self.layers = nn.Sequential(
            CausalConv1d(input_channels, hidden, 3, dilation), nn.GELU(),
            nn.Dropout(dropout), CausalConv1d(hidden, hidden, 3, dilation),
            nn.GELU(), nn.Dropout(dropout))
        self.skip = nn.Identity() if input_channels == hidden else nn.Conv1d(input_channels, hidden, 1)

    def forward(self, x):
        return F.gelu(self.layers(x)+self.skip(x))


class TCNEncoder(nn.Module):
    def __init__(self, channels, hidden, dropout):
        super().__init__()
        self.layers = nn.Sequential(TemporalBlock(channels, hidden, 1, dropout),
                                     TemporalBlock(hidden, hidden, 2, dropout))

    def forward(self, x):
        return self.layers(x.transpose(1, 2)).transpose(1, 2)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len):
        super().__init__()
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        frequency = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32)
                              * (-math.log(10000.)/d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position*frequency)
        pe[:, 1::2] = torch.cos(position*frequency)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x+self.pe[:, :x.size(1)]


class SequenceRegressor(nn.Module):
    """All five neural models return one scalar SOH for each history window."""
    def __init__(self, model_name, history, dropout=.1):
        super().__init__()
        self.model_name = model_name
        hidden = 64
        if model_name in ("LSTM", "BiLSTM"):
            self.rnn = nn.LSTM(11, hidden, num_layers=2, batch_first=True,
                               dropout=dropout, bidirectional=model_name == "BiLSTM")
            output_dim = hidden*(2 if model_name == "BiLSTM" else 1)
        elif model_name == "TCN":
            self.tcn = TCNEncoder(11, hidden, dropout)
            output_dim = hidden
        elif model_name in ("Transformer", "TCN-Transformer"):
            if model_name == "TCN-Transformer":
                self.tcn = TCNEncoder(11, hidden, dropout)
            self.embedding = nn.Linear(11, hidden)
            self.position = PositionalEncoding(hidden, history)
            layer = nn.TransformerEncoderLayer(d_model=hidden, nhead=4,
                dim_feedforward=128, dropout=dropout, activation="gelu",
                batch_first=True)
            self.transformer = nn.TransformerEncoder(layer, num_layers=2)
            output_dim = hidden
        else:
            raise ValueError(model_name)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(output_dim, 1))

    def forward(self, x):
        if self.model_name in ("LSTM", "BiLSTM"):
            _, (hidden, _) = self.rnn(x)
            # Last forward/backward states both summarize the observed history.
            representation = (torch.cat((hidden[-2], hidden[-1]), dim=-1)
                              if self.model_name == "BiLSTM" else hidden[-1])
        elif self.model_name == "TCN":
            representation = self.tcn(x)[:, -1]
        else:
            representation = self.embedding(x)
            if self.model_name == "TCN-Transformer":
                representation = representation + .1*self.tcn(x)
            tokens = self.position(representation)
            # Every position is within the supplied past window; no target input.
            representation = self.transformer(tokens)[:, -1]
        return self.head(representation).squeeze(-1)


def model_parameters(name, args):
    if name == "Ridge":
        return {"alpha": args.ridge_alpha, "input": "flattened history: L*11",
                "fit_intercept": True, "solver": "svd", "target_mode": args.target_mode}
    if name == "XGBoost":
        return {"objective": "reg:squarederror", "eval_metric": "rmse",
                "max_depth": 3, "eta": .03, "min_child_weight": 3,
                "subsample": .8, "colsample_bytree": .8, "lambda": 1.,
                "tree_method": "hist", "nthread": 2, "seed": args.seed,
                "max_boost_rounds": args.xgb_rounds,
                "early_stopping_rounds": args.xgb_patience,
                "target_mode": args.target_mode}
    parameters = {"input_channels": 11, "history": args.seq_len,
                  "hidden": 64, "dropout": .1, "learning_rate": args.learning_rate,
                  "batch_size": args.batch_size, "epochs": args.epochs,
                  "patience": args.patience, "target_mode": args.target_mode,
                  "optimizer": "AdamW",
                  "weight_decay": 1e-4, "loss": "MSE", "gradient_clip": 1.0}
    if name in ("LSTM", "BiLSTM"):
        parameters.update(lstm_layers=2, bidirectional=name == "BiLSTM")
    if name in ("TCN", "TCN-Transformer"):
        parameters.update(kernel_size=3, dilations=[1, 2], convs_per_block=2)
    if name in ("Transformer", "TCN-Transformer"):
        parameters.update(d_model=64, n_heads=4, encoder_layers=2, d_ff=128,
                          positional_encoding="sinusoidal", activation="gelu")
    if name == "TCN-Transformer":
        parameters.update(tcn_fusion="linear_input_embedding + 0.1 * TCN(input)")
    return parameters


def predict_neural(model, x, args, device):
    loader = DataLoader(TensorDataset(torch.from_numpy(x)), batch_size=args.batch_size,
                        shuffle=False, num_workers=0)
    predictions = []
    model.eval()
    with torch.no_grad():
        for (batch,) in loader:
            predictions.extend(model(batch.to(device)).cpu().numpy().tolist())
    return np.asarray(predictions, dtype=float)


def train_neural(name, windows, args, output, device, preprocessor):
    set_seed(args.seed)
    model = SequenceRegressor(name, args.seq_len).float().to(device)
    train = windows["train"]
    loader = DataLoader(TensorDataset(torch.from_numpy(train["x"]),
                                     torch.from_numpy(train["y"])),
                        batch_size=args.batch_size, shuffle=True, num_workers=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate,
                                  weight_decay=1e-4)
    criterion = nn.MSELoss()
    best_loss, best_epoch, stale, best_state = float("inf"), 0, 0, None
    history = []
    for epoch in range(1, args.epochs+1):
        model.train()
        train_sum, count = 0., 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{name}: nonfinite training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            train_sum += loss.item()*len(x)
            count += len(x)
        val_pred = predict_neural(model, windows["validation"]["x"], args, device)
        val_loss = float(np.mean((val_pred-windows["validation"]["y"])**2))
        history.append({"epoch": epoch, "train_mse_scaled": train_sum/count,
                        "validation_mse_scaled": val_loss})
        if np.isfinite(val_loss) and val_loss < best_loss:
            best_loss, best_epoch, stale = val_loss, epoch, 0
            best_state = {key: tensor.detach().cpu().clone()
                          for key, tensor in model.state_dict().items()}
        else:
            stale += 1
        if epoch == 1 or epoch % 10 == 0 or stale >= args.patience:
            LOG.info("%s epoch=%d train=%.6f val=%.6f best=%d", name, epoch,
                     train_sum/count, val_loss, best_epoch)
        if stale >= args.patience:
            break
    if best_state is None:
        raise FloatingPointError(f"{name}: no finite validation checkpoint")
    model.load_state_dict(best_state)
    pd.DataFrame(history).to_csv(output/"training_history.csv", index=False)
    torch.save({"model_name": name, "state_dict": best_state,
                "parameters": model_parameters(name, args), "best_epoch": best_epoch,
                "preprocessing": preprocessor.state()}, output/"best_model.pt")
    result = {split: predict_neural(model, windows[split]["x"], args, device)
              for split in ("validation", "test")}
    return result, {"best_epoch": best_epoch,
                    "trainable_parameters": sum(p.numel() for p in model.parameters())}


def train_tabular(name, windows, args, output):
    x = {split: item["x"].reshape(len(item["x"]), -1)
         for split, item in windows.items()}
    if name == "Ridge":
        model = Ridge(alpha=args.ridge_alpha, fit_intercept=True, solver="svd")
        model.fit(x["train"], windows["train"]["y"])
        joblib.dump(model, output/"ridge_model.joblib")
        result = {split: model.predict(x[split]) for split in ("validation", "test")}
        return result, {"best_epoch": None, "trainable_parameters": None}
    import xgboost as xgb
    dtrain = xgb.DMatrix(x["train"], label=windows["train"]["y"])
    dval = xgb.DMatrix(x["validation"], label=windows["validation"]["y"])
    params = model_parameters(name, args)
    for key in ("max_boost_rounds", "early_stopping_rounds", "target_mode"):
        params.pop(key)
    evaluation = {}
    model = xgb.train(params, dtrain, num_boost_round=args.xgb_rounds,
                      evals=[(dtrain, "train"), (dval, "validation")],
                      early_stopping_rounds=args.xgb_patience,
                      evals_result=evaluation, verbose_eval=False)
    best_rounds = int(model.best_iteration)+1
    model.save_model(str(output/"xgboost_model.json"))
    pd.DataFrame({"round": np.arange(1, len(evaluation["train"]["rmse"])+1),
                  "train_rmse_scaled": evaluation["train"]["rmse"],
                  "validation_rmse_scaled": evaluation["validation"]["rmse"]}).to_csv(
                      output/"training_history.csv", index=False)
    result = {split: model.predict(xgb.DMatrix(x[split]), iteration_range=(0, best_rounds))
              for split in ("validation", "test")}
    write_json(output/"prediction_config.json", {"iteration_range": [0, best_rounds]})
    return result, {"best_epoch": best_rounds, "trainable_parameters": None}


def save_figure(fig, directory, name):
    for extension in ("png", "pdf"):
        fig.savefig(directory/f"{name}.{extension}", dpi=220,
                    bbox_inches="tight", facecolor="white")
    plt.close(fig)


def performance_bars(rows, directory, name="model_performance_bars"):
    scores = {row["model"]: row for row in rows}
    models = [model for model in MODELS if model in scores]
    fig, axes = plt.subplots(2, 2, figsize=(15, 9), constrained_layout=True)
    for ax, metric in zip(axes.flat, ("MAE", "RMSE", "MAPE", "R2")):
        values = [scores[model][metric] if scores[model][metric] is not None
                  else np.nan for model in models]
        x = np.arange(len(models))
        bars = ax.bar(x, values, width=.65, color=[COLORS[m] for m in models])
        ax.bar_label(bars, labels=[f"{value:.5f}" if np.isfinite(value) else "N/A"
                                  for value in values], padding=4, fontsize=8)
        ax.set_xticks(x, models, rotation=25, ha="right", fontsize=9)
        ax.set_title("R²" if metric == "R2" else metric, loc="left")
        finite = [v for v in values if np.isfinite(v)]
        if finite:
            low, high = min(0., min(finite)), max(0., max(finite))
            span = max(high-low, .001)
            ax.set_ylim(low-(.12*span if low < 0 else 0), high+.24*span)
        ax.grid(axis="y", alpha=.15)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    save_figure(fig, directory, name)


def prediction_plots(frame, tables, dataset, output):
    grid = np.arange(int(frame.cycle.iloc[0]), int(frame.cycle.iloc[-1])+1)
    measured = pd.Series(frame.SOH.to_numpy(float), index=frame.cycle).reindex(grid)
    display = measured.interpolate(method="index", limit_area="inside")
    pd.DataFrame({"cycle": grid, "SOH_measured": measured.to_numpy(),
                  "SOH_linear_for_plot": display.to_numpy(),
                  "is_interpolated_for_plot": measured.isna().to_numpy()}).to_csv(
                      output/"soh_linear_for_plot_only.csv", index=False,
                      encoding="utf-8-sig")
    fig, axes = plt.subplots(4, 2, figsize=(14, 14), constrained_layout=True)
    for ax, model in zip(axes.flat, MODELS):
        if model not in tables:
            ax.axis("off")
            continue
        table = tables[model]
        ax.plot(grid, display, color="#555555", lw=1., label="实际值")
        # Reindex keeps gaps where no legal prediction window exists.
        pred_grid = np.arange(int(table.cycle.min()), int(table.cycle.max())+1)
        prediction = table.set_index("cycle").SOH_pred.reindex(pred_grid)
        ax.plot(pred_grid, prediction, color=COLORS[model], ls="--", lw=1.25,
                label=f"{model} 预测值")
        ax.set(title=model, xlabel="Cycle", ylabel="SOH")
        ax.legend(frameon=False, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        single, single_ax = plt.subplots(figsize=(10.5, 5.5), constrained_layout=True)
        single_ax.plot(grid, display, color="#555555", lw=1., label="实际值")
        single_ax.plot(pred_grid, prediction, color=COLORS[model], ls="--", lw=1.3,
                       label="预测值")
        single_ax.set(title=dataset, xlabel="Cycle", ylabel="SOH")
        single_ax.legend(frameon=False)
        single_ax.spines[["top", "right"]].set_visible(False)
        save_figure(single, output/model, "full_life_prediction")
    axes.flat[-1].axis("off")
    fig.suptitle(dataset, fontsize=16)
    save_figure(fig, output, "all_models_predictions")


def overall_plots(rows, output):
    frame = pd.DataFrame(rows)
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), constrained_layout=True)
    datasets = [dataset for dataset in DATASETS if dataset in frame.dataset.unique()]
    width = .105
    centers = np.arange(len(datasets))
    for ax, metric in zip(axes.flat, ("MAE", "RMSE", "MAPE", "R2")):
        for i, model in enumerate(MODELS):
            subset = frame[frame.model.eq(model)].set_index("dataset")
            values = [subset.loc[dataset, metric] if dataset in subset.index else np.nan
                      for dataset in datasets]
            ax.bar(centers+(i-3)*width, values, width=width,
                   color=COLORS[model], label=model)
        ax.set_xticks(centers, datasets)
        ax.set_title("R²" if metric == "R2" else metric, loc="left")
        ax.grid(axis="y", alpha=.17)
        ax.set_axisbelow(True)
    axes.flat[0].legend(frameon=False, ncol=2, fontsize=9)
    save_figure(fig, output, "all_datasets_performance_bars")
    # An editable table contains all four metrics without rounding the CSV.
    cells = [[row["dataset"], row["model"]]+[
        f"{row[key]:.6f}" if row[key] is not None else "N/A"
        for key in ("MAE", "RMSE", "MAPE", "R2")] for row in rows]
    fig, ax = plt.subplots(figsize=(12, max(5, len(rows)*.35+1.2)))
    ax.axis("off")
    table = ax.table(cellText=cells,
                     colLabels=["Dataset", "Model", "MAE", "RMSE", "MAPE", "R²"],
                     loc="center", cellLoc="center", colWidths=[.13, .23, .16, .16, .16, .16])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.65)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#DCE3EB")
        if r == 0:
            cell.set_facecolor("#E2ECF5")
            cell.set_text_props(weight="bold")
        elif ((r-1)//len(MODELS)) % 2 == 0:
            cell.set_facecolor("#F3F7FB")
    save_figure(fig, output, "all_datasets_metrics_table")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path,
                        default=Path("legacy-source-not-bundled"))
    parser.add_argument("--output-root", type=Path,
                        default=Path("legacy-source-not-bundled"))
    parser.add_argument("--seq-len", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=.001)
    parser.add_argument("--ridge-alpha", type=float, default=1.)
    parser.add_argument("--xgb-rounds", type=int, default=1000)
    parser.add_argument("--xgb-patience", type=int, default=50)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--sheet", default=None)
    parser.add_argument("--target-mode", choices=("delta", "absolute"), default="delta",
                        help="delta: predict SOH[t]-SOH[t-1]; absolute reproduces original target")
    args = parser.parse_args()
    if min(args.seq_len, args.epochs, args.patience, args.batch_size,
           args.xgb_rounds, args.xgb_patience) < 1:
        parser.error("History, epochs, batch size and stopping budgets must be positive")
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("learning rate must be finite and positive")
    if not np.isfinite(args.ridge_alpha) or args.ridge_alpha <= 0:
        parser.error("ridge alpha must be finite and positive")
    for dataset in DATASETS:
        if not (args.data_root/dataset).is_dir():
            parser.error(f"Missing data directory: {args.data_root/dataset}")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable; select auto or cpu")
    # All requested model dependencies are checked before starting a long run.
    import xgboost
    output = args.output_root/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(output/"run.log", encoding="utf-8")])
    torch.set_num_threads(2)
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else "cpu" if args.device == "auto" else args.device)
    config = {"datasets": list(DATASETS), "models": list(MODELS),
        "evaluation": "rolling one-step: observed history [t-L,t), target SOH[t]",
        "window_rule": "input and target must be consecutive physical cycle IDs",
        "training": "fixed configurations; validation early stopping; no hyperparameter search",
        "target_mode": args.target_mode,
        "target_definition": ("(SOH[t]-SOH[t-1])/training_SOH_std" if args.target_mode == "delta"
                              else "(SOH[t]-training_SOH_mean)/training_SOH_std"),
        "restoration": ("SOH_prediction=observed_SOH[t-1]+predicted_change" if args.target_mode == "delta"
                         else "SOH_prediction=scaled_prediction*training_SOH_std+training_SOH_mean"),
        "split": "chronological accepted rows: 60/20/20, split by target index",
        "input_columns": FEATURES+["SOH"], "seed": args.seed,
        "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "parameters": {name: model_parameters(name, args) for name in MODELS},
        "versions": {"torch": torch.__version__, "numpy": np.__version__,
                     "pandas": pd.__version__, "xgboost": xgboost.__version__},
        "plot_interpolation": "SOH internal gaps: linear, visualization only",
        "metrics": "measured test points only; MAPE is a ratio"}
    write_json(output/"run_config.json", config)
    status = {dataset: {model: "pending" for model in MODELS} for dataset in DATASETS}
    write_json(output/"run_status.json", status)
    all_rows, failures = [], []
    started = time.perf_counter()
    for dataset in DATASETS:
        folder = output/dataset
        folder.mkdir()
        LOG.info("===== %s =====", dataset)
        try:
            cleaning = SimpleNamespace(**{**FIXED_SETTINGS, "battery": dataset,
                "sheet": args.sheet, "data_dir": str(args.data_root/dataset),
                "output_dir": str(folder)})
            frame = extract_features(load_raw_data(args.data_root/dataset, args.sheet),
                                      cleaning, folder)
            windows, preprocessor, train_end, val_end = make_windows(frame, args.seq_len, args.target_mode)
            write_json(folder/"preprocessing.json", preprocessor.state())
            split_info = {"accepted_cycles": len(frame), "history": args.seq_len,
                "target_mode": args.target_mode,
                "split_rows": {"train": train_end, "validation": val_end-train_end,
                               "test": len(frame)-val_end},
                "split_windows": {k: len(v["indices"]) for k, v in windows.items()},
                "coverage": {"train": len(windows["train"]["indices"])/train_end,
                             "validation": len(windows["validation"]["indices"])/(val_end-train_end),
                             "test": len(windows["test"]["indices"])/(len(frame)-val_end)}}
            write_json(folder/"split.json", split_info)
            distributions = {}
            for split, data in windows.items():
                labels = frame.SOH.to_numpy(float)[data["indices"]]
                distributions[split] = {"SOH_min": float(labels.min()),
                    "SOH_max": float(labels.max()), "SOH_mean": float(labels.mean()),
                    "regression_target_min_scaled": float(data["y"].min()),
                    "regression_target_max_scaled": float(data["y"].max())}
            write_json(folder/"target_distributions.json", distributions)
            pd.DataFrame([{"split": split, "target_row": int(t),
                           "target_cycle": int(frame.cycle.iloc[t]),
                           "history_start_cycle": int(frame.cycle.iloc[t-args.seq_len]),
                           "last_observed_cycle": int(frame.cycle.iloc[t-1])}
                          for split, data in windows.items() for t in data["indices"]]).to_csv(
                folder/"common_window_targets.csv", index=False, encoding="utf-8-sig")
        except Exception as exc:
            LOG.exception("%s preprocessing failed", dataset)
            failures.append({"dataset": dataset, "stage": "preprocessing", "error": str(exc)})
            status[dataset] = {model: {"error": str(exc)} for model in MODELS}
            write_json(output/"run_status.json", status)
            continue
        dataset_rows, tables = [], {}
        for name in MODELS:
            model_folder = folder/name
            model_folder.mkdir()
            status[dataset][name] = "running"
            write_json(output/"run_status.json", status)
            LOG.info("%s / %s", dataset, name)
            model_start = time.perf_counter()
            try:
                write_json(model_folder/"parameters.json", model_parameters(name, args))
                if name in ("Ridge", "XGBoost"):
                    predictions, training_info = train_tabular(name, windows, args, model_folder)
                else:
                    predictions, training_info = train_neural(
                        name, windows, args, model_folder, device, preprocessor)
                elapsed = time.perf_counter()-model_start
                split_metrics = {}
                for split in ("validation", "test"):
                    indices = windows[split]["indices"]
                    prediction = restore_soh(predictions[split], windows[split], preprocessor, args.target_mode)
                    truth = frame.SOH.to_numpy(float)[indices]
                    score = calculate_metrics(truth, prediction)
                    split_metrics[split] = score
                    table = pd.DataFrame({"cycle": frame.cycle.to_numpy(int)[indices],
                        "source_cycle": frame.source_cycle.to_numpy()[indices],
                        "split": split, "SOH_true": truth, "SOH_pred": prediction,
                        "error": prediction-truth,
                        "SOH_last_observed": frame.SOH.to_numpy(float)[indices-1],
                        "target_mode": args.target_mode,
                        "last_observed_cycle": frame.cycle.to_numpy(int)[indices-1]})
                    table.to_csv(model_folder/f"{split}_predictions.csv", index=False, encoding="utf-8-sig")
                    if split == "test":
                        tables[name] = table
                row = {"dataset": dataset, "model": name, "history": args.seq_len,
                       "target_mode": args.target_mode,
                       "test_points": len(tables[name]), **split_metrics["test"],
                       "validation_RMSE": split_metrics["validation"]["RMSE"],
                       "training_seconds": elapsed, **training_info}
                write_json(model_folder/"metrics.json", {"dataset": dataset, "model": name,
                    "evaluation": "rolling one-step with observed historical HI and SOH",
                    "target_mode": args.target_mode,
                    "validation": split_metrics["validation"], "test": split_metrics["test"],
                    "test_points": len(tables[name]), "training_seconds": elapsed,
                    **training_info})
                test = tables[name]
                diagnostics = {"target_mode": args.target_mode,
                    "predicted_SOH_min": float(test.SOH_pred.min()),
                    "predicted_SOH_max": float(test.SOH_pred.max()),
                    "true_SOH_min": float(test.SOH_true.min()),
                    "true_SOH_max": float(test.SOH_true.max()),
                    "predicted_SOH_std": float(test.SOH_pred.std(ddof=0)),
                    "true_SOH_std": float(test.SOH_true.std(ddof=0)),
                    "near_constant_prediction": bool(test.SOH_pred.std(ddof=0)
                        < .1*max(float(test.SOH_true.std(ddof=0)), 1e-12))}
                write_json(model_folder/"forecast_diagnostics.json", diagnostics)
                if diagnostics["near_constant_prediction"]:
                    LOG.warning("%s %s predictions are nearly constant; inspect forecast_diagnostics.json", dataset, name)
                dataset_rows.append(row)
                all_rows.append(row)
                pd.DataFrame(dataset_rows).to_csv(folder/"model_comparison.csv", index=False, encoding="utf-8-sig")
                pd.DataFrame(all_rows).to_csv(output/"all_datasets_model_comparison.csv", index=False, encoding="utf-8-sig")
                LOG.info("%s %s: MAE=%.6f RMSE=%.6f MAPE=%.6f R2=%s", dataset, name,
                         row["MAE"], row["RMSE"], row["MAPE"], row["R2"])
                status[dataset][name] = "complete"
            except Exception as exc:
                LOG.exception("%s / %s failed", dataset, name)
                status[dataset][name] = {"error": str(exc)}
                failures.append({"dataset": dataset, "model": name, "error": str(exc)})
            finally:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                write_json(output/"run_status.json", status)
        if dataset_rows:
            performance_bars(dataset_rows, folder)
            prediction_plots(frame, tables, dataset, folder)
    if all_rows:
        overall_plots(all_rows, output)
    write_json(output/"completion.json", {"completed_models": len(all_rows),
        "requested_models": len(DATASETS)*len(MODELS), "failures": failures,
        "total_seconds": time.perf_counter()-started})
    LOG.info("Results: %s", output)
    if failures:
        raise RuntimeError(f"{len(failures)} runs failed; inspect run.log/run_status.json in {output}")


if __name__ == "__main__":
    main()
