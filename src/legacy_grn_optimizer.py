"""Independent DBO 8x5 for Original / GRN TimeBridge, fixed history 16.

Default H=8/16. Inner 40% train / next 20% search validation; final 60% train /
next 20% checkpoint validation; last 20% test. No test feedback enters search.
"""
from pathlib import Path
import argparse
import copy
import gc
import hashlib
import importlib.util
import json
import logging
import shutil
import time
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = Path("legacy-source-not-bundled")
SOURCE = ROOT/"src/timebridge_backbone.py"
MODEL_NAMES = ("TimeBridge-Original", "TimeBridge-GRNDelta")
LABELS = ("DBO-TimeBridge", "DBO-GRN-TimeBridge")
COLORS = ("#687681", "#2878B5")
LOG = logging.getLogger("independent_dbo")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def options(name, bounds, params):
    choices = list(bounds)
    if name == "n_heads":
        choices = [v for v in choices if params["d_model"] % v == 0]
    elif name == "period":
        choices = [v for v in choices if params["seq_len"] % v == 0
                   and params["seq_len"]//v >= 2]
    elif name == "stable_len":
        choices = [v for v in choices if v <= params["seq_len"]//params["period"]]
    # num_p is the output token count: the existing layer supports expansion.
    # Keeping all legal output sizes also preserves the previous L16 warm start.
    if not choices:
        raise ValueError(f"No compatible candidates for {name}")
    return choices


def decode(position, space, history):
    params = {"seq_len": history}
    for coordinate, (name, bounds) in zip(np.clip(position,0,1), space.items()):
        if isinstance(bounds, list):
            choices = options(name,bounds,params)
            params[name] = choices[min(int(coordinate*len(choices)),len(choices)-1)]
        elif bounds.get("scale") == "log10":
            params[name] = float(10**(np.log10(bounds["min"])+coordinate*(np.log10(bounds["max"])-np.log10(bounds["min"]))))
        else:
            params[name] = float(bounds["min"]+coordinate*(bounds["max"]-bounds["min"]))
    params["learning_rate"] = round(params["learning_rate"],8)
    params["dropout"] = round(params["dropout"],4)
    return params


def encode(params, space, history):
    encoded, previous = [], {"seq_len":history}
    for name,bounds in space.items():
        value = params[name]
        if isinstance(bounds,list):
            choices = options(name,bounds,previous)
            i = int(np.argmin(np.abs(np.asarray(choices)-value)))
            encoded.append((i+.5)/len(choices))
            previous[name] = choices[i]
        elif bounds.get("scale") == "log10":
            encoded.append((np.log10(value)-np.log10(bounds["min"]))/(np.log10(bounds["max"])-np.log10(bounds["min"])))
        else:
            encoded.append((value-bounds["min"])/(bounds["max"]-bounds["min"]))
    return np.clip(encoded,0,1)


def search(m, dbo, frame, name, args, space, initial, horizon, search_end, train_end, folder):
    cache_path = folder/"candidate_cache.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    records, best = [], None
    started = time.perf_counter()

    def objective(position):
        nonlocal best
        params = decode(position,space,args.seq_len)
        key = json.dumps(params,sort_keys=True)
        cached = key in cache
        if not cached:
            trial = SimpleNamespace(**{**vars(args),**params})
            start = time.perf_counter()
            try:
                result = m.fit_model(frame,name,trial,train_end=search_end,val_end=train_end,
                    horizon=horizon,max_epochs=args.search_epochs,patience=args.search_patience,output=None)
                if not np.isfinite(result["validation_rmse"]):
                    raise FloatingPointError("Nonfinite fitness")
                result["error"] = None
            except (FloatingPointError,torch.cuda.OutOfMemoryError) as exc:
                result = {"validation_rmse":None,"best_epoch":None,"error":str(exc)}
            finally:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            result["training_seconds"] = time.perf_counter()-start
            cache[key] = result
            dump(cache_path,cache)
        result = cache[key]
        score = result["validation_rmse"]
        if score is not None and (best is None or score < best["validation_rmse"]):
            best = {"parameters":params,**result}
            dump(folder/"best_parameters.json",best)
        i = len(records)
        records.append({"evaluation":i+1,"generation":i//args.population+1,
            "individual":i%args.population+1,**params,**result,"cached":cached,
            "best_validation_rmse":best["validation_rmse"] if best else None})
        pd.DataFrame(records).to_csv(folder/"search_history.csv",index=False,encoding="utf-8-sig")
        LOG.info("H=%d %s DBO=%d/%d fitness=%s best=%s cached=%s",horizon,name,
            i+1,args.population*args.iterations,score,best["validation_rmse"] if best else None,cached)
        return float(score) if score is not None else float("inf")

    dbo.dung_beetle_optimize(objective,len(space),population=args.population,
        iterations=args.iterations,seed=args.seed,initial_position=encode(initial,space,args.seq_len))
    if best is None:
        raise RuntimeError("No valid search result")
    summary = {"complete":True,"model":name,"horizon":horizon,"population":args.population,
        "iterations":args.iterations,"candidate_evaluations":len(records),
        "unique_candidates_in_this_search":len({json.dumps({k:r[k] for k in initial},sort_keys=True) for r in records}),
        "cached_calls":sum(r["cached"] for r in records),
        "failed_candidates":sum(r["validation_rmse"] is None for r in records),
        "search_seconds_this_invocation":time.perf_counter()-started,
        "search_train_rows":[0,search_end],"search_validation_rows":[search_end,train_end],
        "fitness":"search validation RMSE, nonoverlapping direct forecast blocks",
        "best_validation_rmse":best["validation_rmse"],"fixed_history":args.seq_len,
        "search_dimensions":len(space),"search_space":space,"initial_parameters":initial,
        "budget_convention":"initial population included in the five generations; 8*5=40 objective calls"}
    dump(folder/"search_summary.json",summary)
    dump(folder/"selected_parameters.json",best["parameters"])
    return best["parameters"]


def plot_scores(rows,output):
    table = pd.DataFrame(rows)
    horizons = sorted(table.horizon.unique())
    fig,axes = plt.subplots(2,2,figsize=(13,9),constrained_layout=True)
    centers = np.arange(len(horizons))
    for ax,metric in zip(axes.flat,("MAE","RMSE","MAPE","R2")):
        finite = []
        for i,(name,label,color) in enumerate(zip(MODEL_NAMES,LABELS,COLORS)):
            subset = table[table.model.eq(name)].set_index("horizon")
            values = [float(subset.loc[h,metric]) if h in subset.index else np.nan for h in horizons]
            finite.extend(v for v in values if np.isfinite(v))
            bars = ax.bar(centers+(i-.5)*.34,values,width=.33,label=label,color=color)
            ax.bar_label(bars,labels=[f"{v:.6f}" if np.isfinite(v) else "" for v in values],padding=4,fontsize=9)
        ax.set(title=metric,xlabel="Forecast steps",xticks=centers,xticklabels=horizons)
        if finite:
            lo,hi = min(0.,min(finite)),max(0.,max(finite))
            span = max(hi-lo,.001)
            ax.set_ylim(lo-.1*span if lo<0 else 0.,hi+.2*span)
        ax.grid(axis="y",alpha=.16)
        ax.set_axisbelow(True)
    axes.flat[0].legend(frameon=False)
    fig.savefig(output/"model_performance.png",dpi=220)
    plt.close(fig)


def plot_predictions(frame,tables,folder):
    start = int(len(frame)*.8)
    grid = np.arange(int(frame.cycle.min()),int(frame.cycle.max())+1)
    line = np.interp(grid,frame.cycle,frame.SOH)
    for zoom,title in ((False,"full_life_predictions"),(True,"test_predictions")):
        fig,ax = plt.subplots(figsize=(13,6),constrained_layout=True)
        ax.plot(grid,line,color="black",lw=1.35,label="Observed SOH (joined)")
        for name,label,color in zip(MODEL_NAMES,LABELS,COLORS):
            data = tables[name]
            ax.plot(data.cycle,data.SOH_pred,"--",label=label,color=color,lw=1.2)
        ax.axvline(frame.cycle.iloc[start],ls=":",color="#999999",lw=.8)
        if zoom:
            visible = np.concatenate([frame.SOH.iloc[start:].to_numpy(float)]+[d.SOH_pred.to_numpy(float) for d in tables.values()])
            pad = max(float(np.ptp(visible))*.06,.01)
            ax.set_xlim(frame.cycle.iloc[start]-2,frame.cycle.iloc[-1]+2)
            ax.set_ylim(visible.min()-pad,visible.max()+pad)
        ax.set(title="CS2_37",xlabel="Cycle",ylabel="SOH")
        ax.grid(alpha=.14)
        ax.legend(frameon=False)
        fig.savefig(folder/f"{title}.png",dpi=220)
        plt.close(fig)


def plot_search(folder,horizon,args):
    fig,ax = plt.subplots(figsize=(10,5),constrained_layout=True)
    for name,label,color in zip(MODEL_NAMES,LABELS,COLORS):
        file = folder/name/"search_history.csv"
        if file.exists():
            data = pd.read_csv(file)
            ax.plot(data.evaluation,data.best_validation_rmse,label=label,color=color)
    ax.set(title="CS2_37",xlabel="Candidate evaluations",ylabel="Best search validation RMSE")
    ax.legend(frameon=False)
    ax.grid(alpha=.16)
    fig.savefig(folder/"DBO_convergence.png",dpi=220)
    plt.close(fig)


def write_summary(rows,output):
    lines = ["# Independent DBO: TimeBridge vs GRN-TimeBridge","",
        "History fixed at 16. Each model and horizon independently receives DBO 8x5 (40 objective calls).",
        "Search: first 40% fit / next 20% fitness. Final: first 60% fit / next 20% checkpoint selection.",
        "Last 20% measured labels for test only. MAPE ratio. One seed; exploratory evidence.","",
        "| Steps | Model | MAE | RMSE | MAPE | R2 | Best epoch |",
        "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['horizon']} | {r['model']} | {r['MAE']:.6f} | {r['RMSE']:.6f} | {r['MAPE']:.6f} | {r['R2']:.6f} | {r['best_epoch']} |")
    lines += ["","Compare selected_parameters.json separately for each model/horizon.",
        "Shared search ranges and trial caps do not imply identical wall time; GRN adds computation.",
        "GRN-specific structure and gate initialization are fixed, not independently optimized.",
        "The test split has been used in earlier exploratory experiments; repeated comparisons are not a fresh confirmatory test."]
    (output/"summary.md").write_text("\n".join(lines),encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root",type=Path,default=REFERENCE)
    parser.add_argument("--output-root",type=Path,default=ROOT/"results/CS2_37_independent_DBO_L16")
    parser.add_argument("--horizons",type=int,nargs="+",choices=(8,16),default=[8,16])
    parser.add_argument("--population",type=int,default=8)
    parser.add_argument("--iterations",type=int,default=5)
    parser.add_argument("--search-epochs",type=int,default=30)
    parser.add_argument("--search-patience",type=int,default=6)
    parser.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    parser.add_argument("--resume",type=Path)
    cli = parser.parse_args()
    if len(set(cli.horizons))!=len(cli.horizons) or cli.population<8 or min(cli.iterations,cli.search_epochs,cli.search_patience)<1:
        parser.error("Distinct horizons, population>=8 and positive budgets required")
    if cli.device=="cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    m = load_module("independent_grn",SOURCE)
    dbo = load_module("independent_dbo_algorithm",ROOT/"src/dung_beetle_optimizer.py")
    historical = json.loads((cli.reference_root/"run_config.json").read_text(encoding="utf-8"))["arguments"]
    initial = json.loads((cli.reference_root/"horizon_32/TimeBridge/selected_parameters.json").read_text(encoding="utf-8"))
    initial["seq_len"] = 16
    space = {k:copy.deepcopy(v) for k,v in m.SEARCH_SPACE.items() if k!="seq_len"}
    args = SimpleNamespace(**{**m.FIXED_SETTINGS,**historical,**initial,
        "population":cli.population,"iterations":cli.iterations,
        "search_epochs":cli.search_epochs,"search_patience":cli.search_patience,
        "device":cli.device,"battery":"CS2_37"})
    frame = pd.read_csv(cli.reference_root/"health_factors.csv")
    search_end,train_end,test_start = int(len(frame)*.4),int(len(frame)*.6),int(len(frame)*.8)
    if (not np.isfinite(frame.SOH).all() or not np.all(np.diff(frame.cycle.to_numpy(float))>0)
        or min(train_end-search_end,test_start-train_end,len(frame)-test_start)<max(cli.horizons)):
        parser.error("Invalid measured dataset or split sizes")
    output = cli.resume or cli.output_root/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True,exist_ok=True)
    config = {"dataset":"CS2_37","history_length":16,"horizons":cli.horizons,
        "models":list(MODEL_NAMES),"reference_root":str(cli.reference_root),
        "arguments":vars(args),"search_space":space,"search_dimensions":len(space),
        "initial_parameters":initial,"budget_per_search":cli.population*cli.iterations,
        "searches":len(cli.horizons)*2,"seed":args.seed,
        "search_train_rows":[0,search_end],"search_validation_rows":[search_end,train_end],
        "final_train_rows":[0,train_end],"final_validation_rows":[train_end,test_start],
        "test_rows":[test_start,len(frame)],"fitness":"inner validation RMSE",
        "selection":"outer validation MSE selects final epoch; test never selects parameters or epoch",
        "GRN_structure":"unchanged; gate .5 initial, zero delta head, slope windows 8/16",
        "MAPE":"ratio","interpolation":"plot only",
        "source_sha256":hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "dbo_sha256":hashlib.sha256((ROOT/"src/dung_beetle_optimizer.py").read_bytes()).hexdigest()}
    if cli.resume:
        old = json.loads((output/"run_config.json").read_text(encoding="utf-8"))
        if old!=config:
            raise ValueError("Resume configuration differs")
    else:
        dump(output/"run_config.json",config)
        frame.to_csv(output/"health_factors.csv",index=False,encoding="utf-8-sig")
        for file in (SOURCE,ROOT/"src/dung_beetle_optimizer.py",Path(__file__)):
            shutil.copy2(file,output/file.name)
    logging.basicConfig(level=logging.INFO,format="%(asctime)s | %(message)s",
        handlers=[logging.StreamHandler(),logging.FileHandler(output/"run.log",encoding="utf-8")])
    # fit_model normally logs epochs; search progress already records every trial.
    m.LOG.setLevel(logging.WARNING)
    torch.set_num_threads(2)
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
    def png_only(fig,folder,name):
        fig.savefig(folder/f"{name}.png",dpi=220,bbox_inches="tight")
        plt.close(fig)
    m.save_figure = png_only
    status_file = output/"run_status.json"
    status = json.loads(status_file.read_text(encoding="utf-8")) if cli.resume and status_file.exists() else {}
    rows,parameters = [],[]
    LOG.info("Output: %s",output)
    LOG.info("Fixed L16; %d searches; %d candidates/search; inner split=%d/%d; outer val=%d; test=%d",
        len(cli.horizons)*2,cli.population*cli.iterations,search_end,train_end-search_end,
        test_start-train_end,len(frame)-test_start)
    try:
        for h in cli.horizons:
            folder = output/f"horizon_{h:02d}"
            folder.mkdir(exist_ok=True)
            tables = {}
            for name in MODEL_NAMES:
                destination = folder/name
                destination.mkdir(exist_ok=True)
                key = f"H{h}:{name}"
                completed = destination/"search_summary.json"
                if cli.resume and completed.exists() and json.loads(completed.read_text())["complete"]:
                    params = json.loads((destination/"selected_parameters.json").read_text())
                else:
                    status[key] = "searching"
                    dump(status_file,status)
                    params = search(m,dbo,frame,name,args,space,initial,h,search_end,train_end,destination)
                parameters.append({"horizon":h,"model":name,**params})
                pd.DataFrame(parameters).to_csv(output/"selected_parameters_comparison.csv",index=False,encoding="utf-8-sig")
                plot_search(folder,h,args)
                if cli.resume and status.get(key)=="complete":
                    table = pd.read_csv(destination/"test_predictions.csv")
                    row = json.loads((destination/"metrics.json").read_text(encoding="utf-8"))
                else:
                    status[key] = "final_training"
                    dump(status_file,status)
                    final_args = SimpleNamespace(**{**vars(args),**params})
                    LOG.info("H=%d %s final training: selected=%s",h,name,params)
                    final_start = time.perf_counter()
                    result = m.fit_model(frame,name,final_args,train_end=train_end,val_end=test_start,
                        horizon=h,max_epochs=args.epochs,patience=args.patience,output=destination,test_end=len(frame))
                    pred = np.asarray(result.pop("pred"),float)
                    origins = np.asarray(result.pop("forecast_origins"),int)
                    table = pd.DataFrame({"cycle":frame.cycle.iloc[test_start:].to_numpy(int),
                        "SOH_true":frame.SOH.iloc[test_start:].to_numpy(float),"SOH_pred":pred,
                        "forecast_origin_row":origins,"last_observed_cycle":frame.cycle.to_numpy(int)[origins-1],
                        "horizon_step":np.arange(test_start,len(frame))-origins+1})
                    table.to_csv(destination/"test_predictions.csv",index=False,encoding="utf-8-sig")
                    row = {"horizon":h,"model":name,"history_length":16,"test_points":len(table),
                        **m.metrics(table.SOH_true,table.SOH_pred),**result,
                        "final_training_seconds":time.perf_counter()-final_start}
                    dump(destination/"metrics.json",row)
                    pd.DataFrame([{"horizon_step":int(step),"points":len(part),
                                   **m.metrics(part.SOH_true,part.SOH_pred)}
                        for step,part in table.groupby("horizon_step")]).to_csv(destination/"metrics_by_lead.csv",index=False)
                expected_origins = np.repeat(np.arange(test_start,len(frame),h),h)[:len(table)]
                if (not np.array_equal(table.cycle,frame.cycle.iloc[test_start:])
                    or not np.allclose(table.SOH_true,frame.SOH.iloc[test_start:],atol=1e-10,rtol=0)
                    or not np.array_equal(table.forecast_origin_row,expected_origins)
                    or not np.isfinite(table.SOH_pred).all()):
                    raise ValueError("Final prediction target/origin audit failed")
                tables[name] = table
                rows.append(row)
                status[key] = "complete"
                dump(status_file,status)
                pd.DataFrame(rows).to_csv(output/"comparison.csv",index=False,encoding="utf-8-sig")
                write_summary(rows,output)
                plot_scores(rows,output)
                LOG.info("H=%d %s complete: MAE=%.6f RMSE=%.6f MAPE=%.6f best_epoch=%d",
                    h,name,row["MAE"],row["RMSE"],row["MAPE"],row["best_epoch"])
            plot_predictions(frame,tables,folder)
        dump(output/"completion.json",{"complete":True,"final_models":len(rows),"searches":len(parameters),"output":str(output)})
    except Exception as exc:
        status["error"] = str(exc)
        dump(status_file,status)
        LOG.exception("Independent DBO failed")
        raise
    LOG.info("All independent DBO experiments complete: %s",output)
    print(output,flush=True)


if __name__=="__main__":
    main()
