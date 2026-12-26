"""Transfer CS2_37 hyperparameters to CS2_35/36/38, L64 H8, three seeds.

Independent per-battery training; no pretrained-weight transfer or new DBO.
Original TimeBridge, plain residual MLP, complete A3+D1+D2+D3 residual MLP.
"""
from pathlib import Path
import argparse
import gc
import hashlib
import json
import logging
import shutil
from datetime import datetime
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from residual_training import load,dump,digest,train_corrector,evaluate,ResidualMLP,forecast_origins
from wavelet_residual import WaveletResidualMLP,audit_predictions,export_bands
from split_protocol import verify_decomposition

ROOT=Path(__file__).resolve().parents[1]
REFERENCE=ROOT/"results/CS2_37_timebridge_mlp_residual_L64/20261127_112119_040680"
FEATURE_ROOT=ROOT/"results/CS2_other_grn_delta_ablation/20261125_214928_566020"
NAMES=("TimeBridge","TimeBridge-MLP","TimeBridge-WaveletMLP")
COLORS=("#75808B","#D19737","#247CB4")
SEEDS=(2026,2027,2028)
EXTRACTION_KEYS=("sheet","rated_capacity","cc_step","cv_step","discharge_step","current_threshold","cutoff_voltage",
    "cutoff_tolerance","ic_voltage_step","hampel_window","hampel_n_sigma","capacity_mad_epsilon","exclude_cycles",
    "voltage_min","voltage_max","max_abs_current","max_resistance","max_invalid_fraction","max_sample_gap",
    "sample_gap_ratio","charge_voltage","charge_voltage_tolerance","cv_end_current","cv_current_tolerance",
    "voltage_spike_threshold","spike_return_tolerance","short_interval_ratio","min_sample_interval","slope_warning_threshold")
LOG=logging.getLogger("other_cs2_wavelet_mlp")


def plot_predictions(frame,tables,dataset,folder,names=NAMES,colors=COLORS,prediction_linestyle="--"):
    start=int(len(frame)*.8);grid=np.arange(int(frame.cycle.min()),int(frame.cycle.max())+1)
    visual=np.interp(grid,frame.cycle,frame.SOH)
    for zoom,filename in ((False,"full_life_predictions.png"),(True,"test_predictions.png")):
        fig,ax=plt.subplots(figsize=(13,6),constrained_layout=True)
        ax.plot(grid,visual,color="black",lw=1.4,label="Observed SOH")
        for name,color in zip(names,colors):
            t=tables[name];ax.plot(t.cycle,t.SOH_pred,linestyle=prediction_linestyle,lw=1.15,label=name,color=color)
        if zoom:
            visible=np.concatenate([frame.SOH.iloc[start:].to_numpy(),*[t.SOH_pred.to_numpy() for t in tables.values()]])
            pad=max(float(np.ptp(visible))*.06,.01)
            ax.set_xlim(frame.cycle.iloc[start]-2,frame.cycle.iloc[-1]+2);ax.set_ylim(visible.min()-pad,visible.max()+pad)
        ax.axvline(frame.cycle.iloc[start],ls=":",color="#999999")
        ax.set(title=dataset,xlabel="Cycle",ylabel="SOH");ax.legend(frameon=False);ax.grid(alpha=.14)
        fig.savefig(folder/filename,dpi=220);plt.close(fig)


def aggregate(rows,out,names=NAMES,colors=COLORS):
    NAMES=names;COLORS=colors
    data=pd.DataFrame(rows);data.to_csv(out/"all_seed_metrics.csv",index=False,encoding="utf-8-sig")
    summary=[];paired=[]
    for dataset,g in data.groupby("dataset",sort=True):
        if len(g)!=3*len(NAMES):continue
        for name in NAMES:
            part=g[g.model.eq(name)]
            summary.append({"dataset":dataset,"model":name,"seeds":len(part),"test_points":int(part.test_points.iloc[0]),
                **{f"{m}_{s}":float(getattr(part[m],s)()) for m in ("MAE","RMSE","MAPE","R2") for s in ("mean","std")},
                "zero_correction_seeds":int(part.best_epoch.eq(0).sum()) if name!=NAMES[0] else 0})
        for control in NAMES[:-1]:
            a=g[g.model.eq(NAMES[-1])].set_index("seed");b=g[g.model.eq(control)].set_index("seed")
            for seed in SEEDS:
                paired.append({"dataset":dataset,"seed":seed,"treatment":NAMES[-1],"control":control,
                    **{f"{m}_reduction_percent":float(100*(1-a.loc[seed,m]/b.loc[seed,m])) for m in ("MAE","RMSE","MAPE")}})
        local=[r for r in summary if r["dataset"]==dataset]
        fig,axes=plt.subplots(2,2,figsize=(13,9));x=np.arange(len(NAMES))
        display_names={"TimeBridge":"TimeBridge","TimeBridge-MLP":"+ Plain MLP","TimeBridge-WaveletMLP":"+ Full wavelet MLP","TimeBridge-DetailMLP":"+ Detail MLP","TimeBridge-FullWavelet-ECA":"+ Full wavelet + ECA"}
        display_names["TimeBridge-WaveletMLP-SpikeClean"] = "+ Cleaned wavelet\nMLP"
        display_names["TimeBridge-RobustWaveletMLP"] = "+ Robust wavelet\nMLP"
        display_names["TimeBridge-ThresholdWaveletMLP"] = "+ Learned threshold\nwavelet MLP"
        display_names["TimeBridge-MLP-Huber"] = "+ Plain MLP\nHuber"
        display_names["TimeBridge-MLP-OutputScale"] = "+ Plain MLP\noutput coefficient"
        display_names["TimeBridge-CycleGap"] = "+ Cycle gaps"
        display_names["TimeBridge-CycleGap-MLP"] = "+ Cycle gaps\n+ plain MLP"
        for ax,metric in zip(axes.flat,("MAE","RMSE","MAPE","R2")):
            means=np.asarray([r[f"{metric}_mean"] for r in local]);stds=np.asarray([r[f"{metric}_std"] for r in local])
            bars=ax.bar(x,means,yerr=stds,capsize=4,color=COLORS,alpha=.8)
            ax.bar_label(bars,labels=[f"{v:.6f}\n±{s:.6f}" for v,s in zip(means,stds)],padding=4,fontsize=9)
            for i,seed in enumerate(SEEDS):
                v=[float(g[g.seed.eq(seed)&g.model.eq(n)][metric].iloc[0]) for n in NAMES]
                ax.scatter(x+(i-1)*.1,v,s=23,marker=("o","s","^")[i],color="#222222",label=f"seed {seed}",zorder=4)
            lo=min(0,float((means-stds).min()));hi=float((means+stds).max());span=max(hi-lo,.001)
            ax.set_ylim(lo-.1*span if lo<0 else 0,hi+.3*span)
            ax.set(title=metric,xticks=x,xticklabels=[display_names.get(n,n) for n in NAMES]);ax.tick_params(axis="x",labelsize=8);ax.grid(axis="y",alpha=.15);ax.set_axisbelow(True)
        fig.suptitle(dataset);fig.legend(*axes.flat[0].get_legend_handles_labels(),loc="upper center",bbox_to_anchor=(.5,.95),ncol=3,frameon=False)
        fig.tight_layout(rect=(0,0,1,.91));fig.savefig(out/dataset/"model_performance_mean_std.png",dpi=220);plt.close(fig)
    if not summary:return
    pd.DataFrame(summary).to_csv(out/"mean_std_metrics.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(paired).to_csv(out/"paired_seed_effects.csv",index=False,encoding="utf-8-sig")
    complete=pd.DataFrame(summary);datasets=sorted(complete.dataset.unique());x=np.arange(len(datasets))
    fig,axes=plt.subplots(2,2,figsize=(14,9))
    for ax,metric in zip(axes.flat,("MAE","RMSE","MAPE","R2")):
        upper=[];lower=[]
        for j,(name,color) in enumerate(zip(NAMES,COLORS)):
            g=complete[complete.model.eq(name)].set_index("dataset")
            mean=np.asarray([g.loc[d,f"{metric}_mean"] for d in datasets]);std=np.asarray([g.loc[d,f"{metric}_std"] for d in datasets])
            width=.8/len(NAMES)
            bars=ax.bar(x+(j-(len(NAMES)-1)/2)*width,mean,yerr=std,capsize=3,width=width*.96,label=name,color=color)
            ax.bar_label(bars,labels=[f"{v:.5f}" for v in mean],padding=4,fontsize=8,rotation=35)
            upper.extend(mean+std);lower.extend(mean-std)
        lo=min(0,min(lower));hi=max(upper);span=max(hi-lo,.001)
        ax.set_ylim(lo-.1*span if lo<0 else 0,hi+.3*span)
        ax.set(title=metric,xticks=x,xticklabels=datasets);ax.grid(axis="y",alpha=.15);ax.set_axisbelow(True)
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc="upper center",ncol=min(4,len(NAMES)),frameon=False)
    fig.tight_layout(rect=(0,0,1,.95));fig.savefig(out/"all_datasets_performance.png",dpi=220);plt.close(fig)
    lines=["# Other CS2 batteries: residual MLP comparison","",
        "Transfer hyperparameters from CS2_37; train weights independently for each battery/seed.",
        "L64 H8; db3 level3, variants as labelled; seeds2026/2027/2028; no new DBO.",
        "50/10/10/10/20 chronological split per battery; mean ± sample std (ddof=1).","",
        "| Battery | Model | MAE | RMSE | MAPE | R2 | Zero correction seeds |","|---|---|---|---|---|---|---|"]
    for r in summary:
        cells=[f"{r[f'{m}_mean']:.6f} ± {r[f'{m}_std']:.6f}" for m in ("MAE","RMSE","MAPE","R2")]
        lines.append(f"| {r['dataset']} | {r['model']} | "+" | ".join(cells)+f" | {r['zero_correction_seeds']} |")
    for (dataset,control),g in pd.DataFrame(paired).groupby(["dataset","control"]):
        lines.append(f"\n{dataset}: {NAMES[-1]} vs {control}: MAE improves in {int(g.MAE_reduction_percent.gt(0).sum())}/3 seeds; mean paired reduction {g.MAE_reduction_percent.mean():.2f}%.")
    lines.extend(["","Full wavelet MLP has 6184 parameters vs plain MLP 4072; features and effective capacity change together.",
        "Epoch zero is validation-selected no correction, not evidence of a successful learned correction.",
        "Measured raw targets; MAPE ratio; actual SOH interpolation for plots only. H counts accepted records.",
        "Same seed's variants share one frozen target-battery base; each battery fits its own preprocessing.",
        "These batteries have been used in previous exploratory experiments; this is additional-battery validation, not a pristine external holdout."])
    (out/"summary.md").write_text("\n".join(lines),encoding="utf-8")


def verify(seed_folder,m,frame,values,processor,bounds,cfg,seed,device):
    folder=seed_folder/"horizon_08"
    bckpt=torch.load(folder/NAMES[0]/"best_model.pt",map_location="cpu",weights_only=True)
    assert bckpt["parameters"]==cfg["parameters"] and bckpt["train_end"]==bounds[0] and bckpt["validation_end"]==bounds[1]
    for key in ("fill","mean","std"):np.testing.assert_allclose(bckpt["preprocessing"][key],processor.state()[key],atol=1e-10,rtol=0)
    history=pd.read_csv(folder/NAMES[0]/"training_history.csv")
    assert int(history.loc[history.validation_mse_scaled.idxmin(),"epoch"])==bckpt["best_epoch"]
    base=m.build_plain_timebridge(SimpleNamespace(**bckpt["model_config"]))
    base.load_state_dict(bckpt["model_state_dict"]);base.to(device).eval();before=digest(base)
    p,_=m.forecast_blocks(base,values,64,8,bounds[-1],len(frame),device)
    raw=pd.read_csv(folder/NAMES[0]/"test_predictions.csv")
    np.testing.assert_allclose(raw.SOH_pred,p*processor.std[-1]+processor.mean[-1],atol=1e-6,rtol=0)
    for name in NAMES:
        table=pd.read_csv(folder/name/"test_predictions.csv");audit_predictions(table,frame,8,bounds[-1])
        row=json.loads((folder/name/"metrics.json").read_text(encoding="utf-8"));assert row["seed"]==seed
        for key,v in m.metrics(table.SOH_true,table.SOH_pred).items():np.testing.assert_allclose(row[key],v,atol=1e-10,rtol=0)
        if name==NAMES[0]:continue
        ckpt=torch.load(folder/name/"best_corrector.pt",map_location="cpu",weights_only=True)
        assert ckpt["residual_fit_rows"]==bounds[1:3] and ckpt["residual_selection_rows"]==bounds[2:4]
        history=pd.read_csv(folder/name/"training_history.csv")
        assert int(history.loc[history.validation_mse.idxmin(),"epoch"])==ckpt["best_epoch"]==row["best_epoch"]
        cls=ResidualMLP if name==NAMES[1] else WaveletResidualMLP
        model=cls(64,11,8);model.load_state_dict(ckpt["model_state_dict"]);model.to(device).eval();hash_before=digest(model)
        replay,comp=evaluate(base,model,values,frame,8,bounds[-1],processor,device)
        np.testing.assert_allclose(table.SOH_pred,replay["TimeBridge-MLP"].SOH_pred,atol=1e-6,rtol=0)
        saved=pd.read_csv(folder/name/"forecast_components.csv")
        for key in ("base_SOH","MLP_residual_SOH","final_SOH"):np.testing.assert_allclose(saved[key],comp[key],atol=1e-6,rtol=0)
        np.testing.assert_allclose(saved.base_SOH+saved.MLP_residual_SOH,table.SOH_pred,atol=1e-6,rtol=0)
        for filename,left,right in (("residual_training_samples.csv",bounds[1],bounds[2]),("residual_validation_samples.csv",bounds[2],bounds[3])):
            samples=pd.read_csv(folder/name/filename)
            assert samples.target_row.between(left,right-1).all() and (samples.last_input_row==samples.forecast_origin_row-1).all()
            np.testing.assert_allclose(samples.SOH_true_scaled,values[samples.target_row.to_numpy(int),-1],atol=1e-7,rtol=0)
            np.testing.assert_allclose(samples.residual_target_scaled,samples.SOH_true_scaled-samples.base_prediction_scaled,atol=1e-7,rtol=0)
            origins=samples.forecast_origin_row.unique();bp=forecast_origins(base,values,origins,64,device);lookup={o:i for i,o in enumerate(origins)}
            np.testing.assert_allclose(samples.base_prediction_scaled,[bp[lookup[o],h-1] for o,h in zip(samples.forecast_origin_row,samples.horizon_step)],atol=1e-6,rtol=0)
        assert digest(model)==hash_before and digest(base)==before
        del model
    band_error=export_bands(values,frame,bounds[-1],8,processor,folder,device,64)
    report={"passed":True,"seed":seed,"measured_targets_and_origins":True,"checkpoint_replay":True,
        "train_only_preprocessing":True,"best_epochs_verified":True,"out_of_base_selection_residuals_verified":True,
        "shared_frozen_base_hash":before,"no_test_weight_updates":True,"historical_bands_reconstruction_max_scaled_error":band_error}
    dump(seed_folder/"artifact_verification.json",report)
    del base;gc.collect()
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets",nargs="+",choices=("CS2_35","CS2_36","CS2_38"),default=["CS2_35","CS2_36","CS2_38"])
    parser.add_argument("--reference",type=Path,default=REFERENCE)
    parser.add_argument("--feature-root",type=Path,default=FEATURE_ROOT)
    parser.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    cli=parser.parse_args()
    if len(set(cli.datasets))!=len(cli.datasets):parser.error("Duplicate datasets")
    if cli.device=="cuda" and not torch.cuda.is_available():parser.error("CUDA unavailable")
    device=torch.device("cuda" if cli.device=="auto" and torch.cuda.is_available() else "cpu" if cli.device=="auto" else cli.device)
    cfg=json.loads((cli.reference/"run_config.json").read_text(encoding="utf-8"))
    feature_cfg=json.loads((cli.feature_root/"run_config.json").read_text(encoding="utf-8"))
    for key in EXTRACTION_KEYS:
        if cfg["arguments"].get(key)!=feature_cfg["arguments"].get(key):raise ValueError(f"Extraction mismatch: {key}")
    assert cfg["parameters"]["seq_len"]==64
    m=load("other_battery_mlp_base",cli.reference/"timebridge_backbone.py")
    out=ROOT/"results/CS2_other_wavelet_mlp_ablation_L64_H8"/datetime.now().strftime("%Y%m%d_%H%M%S_%f");out.mkdir(parents=True)
    logging.basicConfig(level=logging.INFO,format="%(asctime)s | %(message)s",handlers=[logging.StreamHandler(),logging.FileHandler(out/"run.log",encoding="utf-8")])
    torch.set_num_threads(2)
    dump(out/"run_config.json",{"datasets":cli.datasets,"models":NAMES,"seeds":SEEDS,"history":64,"horizon":8,
        "parameters":cfg["parameters"],"arguments":cfg["arguments"],"parameter_reference":str(cli.reference),
        "feature_source":str(cli.feature_root),"feature_extraction_settings_verified":list(EXTRACTION_KEYS),
        "split":[.5,.1,.1,.1,.2],"transfer":"hyperparameters only; independent target-battery training",
        "new_DBO":False,"wavelet":"db3 level3 symmetric history only, A3 + D1/D2/D3 features","MAPE":"ratio"})
    dump(out/"decomposition_verification.json",verify_decomposition())
    for path in (Path(__file__),ROOT/"src/residual_training.py",ROOT/"src/wavelet_residual.py",ROOT/"src/split_protocol.py",cli.reference/"timebridge_backbone.py"):
        shutil.copy2(path,out/path.name)
    rows=[];status={};reports=[];hashes=[]
    LOG.info("Output: %s",out)
    try:
        for dataset in cli.datasets:
            dataset_out=out/dataset;dataset_out.mkdir()
            source=cli.feature_root/dataset/"health_factors.csv";frame=pd.read_csv(source)
            if not np.isfinite(frame.SOH).all() or not np.all(np.diff(frame.cycle)>0):raise ValueError("Invalid measured data")
            bounds=[int(len(frame)*p) for p in (.5,.6,.7,.8)]
            if bounds[0]<64+8 or bounds[2]-bounds[1]<8:raise ValueError("Insufficient rows")
            processor=m.TrainOnlyPreprocessor();values=processor.fit_transform(frame,bounds[0])
            frame.to_csv(dataset_out/"health_factors.csv",index=False,encoding="utf-8-sig")
            dump(dataset_out/"data_provenance.json",{"source":str(source),"sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
                "rows":len(frame),"bounds":bounds,"extraction_settings_match_CS2_37":True})
            LOG.info("%s rows=%d bounds=%s test=%d",dataset,len(frame),bounds,len(frame)-bounds[-1])
            for seed in SEEDS:
                seed_out=dataset_out/f"seed_{seed}";folder=seed_out/"horizon_08";folder.mkdir(parents=True)
                for name in NAMES:(folder/name).mkdir()
                args=SimpleNamespace(**{**cfg["arguments"],**cfg["parameters"],"battery":dataset,"seed":seed,"device":str(device)})
                dump(seed_out/"run_config.json",{"dataset":dataset,"seed":seed,"parameters":cfg["parameters"],"arguments":vars(args),"bounds":bounds})
                key=f"{dataset}:{seed}";status[key]="training_base";dump(out/"run_status.json",status)
                LOG.info("Training %s seed=%d base",dataset,seed)
                info=m.fit_model(frame,"TimeBridge-Original",args,train_end=bounds[0],val_end=bounds[1],test_end=bounds[1]+1,
                    horizon=8,max_epochs=args.epochs,patience=args.patience,output=folder/NAMES[0])
                bckpt=torch.load(folder/NAMES[0]/"best_model.pt",map_location="cpu",weights_only=True)
                base=m.build_plain_timebridge(SimpleNamespace(**bckpt["model_config"]))
                base.load_state_dict(bckpt["model_state_dict"]);base.to(device).eval()
                for p in base.parameters():p.requires_grad_(False)
                before=digest(base)
                pred,origins=m.forecast_blocks(base,values,64,8,bounds[-1],len(frame),device)
                start=bounds[-1];tables={}
                table=pd.DataFrame({"cycle":frame.cycle.iloc[start:].to_numpy(int),"SOH_true":frame.SOH.iloc[start:].to_numpy(float),
                    "SOH_pred":pred*processor.std[-1]+processor.mean[-1],"forecast_origin_row":origins,
                    "last_observed_cycle":frame.cycle.to_numpy(int)[origins-1],"horizon_step":np.arange(start,len(frame))-origins+1})
                table.to_csv(folder/NAMES[0]/"test_predictions.csv",index=False,encoding="utf-8-sig");tables[NAMES[0]]=table
                seed_rows=[{"dataset":dataset,"seed":seed,"horizon":8,"model":NAMES[0],"test_points":len(table),
                    **m.metrics(table.SOH_true,table.SOH_pred),"best_epoch":info["best_epoch"],"corrector_parameters":0}]
                dump(folder/NAMES[0]/"metrics.json",seed_rows[0])
                for name,cls in ((NAMES[1],ResidualMLP),(NAMES[2],WaveletResidualMLP)):
                    status[key]=f"training_{name}";dump(out/"run_status.json",status);LOG.info("Training %s seed=%d %s",dataset,seed,name)
                    model,info=train_corrector(base,values,args,8,bounds,folder/name,device,model_factory=cls)
                    replay,comp=evaluate(base,model,values,frame,8,start,processor,device)
                    table=replay["TimeBridge-MLP"];tables[name]=table
                    table.to_csv(folder/name/"test_predictions.csv",index=False,encoding="utf-8-sig")
                    comp.to_csv(folder/name/"forecast_components.csv",index=False,encoding="utf-8-sig")
                    assert digest(base)==before
                    row={"dataset":dataset,"seed":seed,"horizon":8,"model":name,"test_points":len(table),
                        **m.metrics(table.SOH_true,table.SOH_pred),"best_epoch":info["best_epoch"],"corrector_parameters":info["trainable_parameters"]}
                    seed_rows.append(row);dump(folder/name/"metrics.json",row)
                    LOG.info("%s seed=%d %s MAE=%.6f RMSE=%.6f MAPE=%.6f best=%d",dataset,seed,name,row["MAE"],row["RMSE"],row["MAPE"],row["best_epoch"])
                    del model;gc.collect()
                del base;gc.collect()
                for name,table in tables.items():
                    pd.DataFrame([{"horizon_step":int(s),"points":len(g),**m.metrics(g.SOH_true,g.SOH_pred)} for s,g in table.groupby("horizon_step")]).to_csv(folder/name/"metrics_by_lead.csv",index=False)
                report=verify(seed_out,m,frame,values,processor,bounds,cfg,seed,device)
                report["dataset"]=dataset;reports.append(report);hashes.append(report["shared_frozen_base_hash"])
                plot_predictions(frame,tables,dataset,folder)
                pd.DataFrame(seed_rows).to_csv(seed_out/"comparison.csv",index=False,encoding="utf-8-sig")
                rows.extend(seed_rows);aggregate(rows,out)
                status[key]="complete_verified";dump(out/"run_status.json",status)
                LOG.info("Completed and verified %s seed=%d",dataset,seed)
                if torch.cuda.is_available():torch.cuda.empty_cache()
        assert len(set(hashes))==len(cli.datasets)*3 and len(rows)==len(cli.datasets)*9
        summary=pd.read_csv(out/"mean_std_metrics.csv").set_index(["dataset","model"])
        for (dataset,name),g in pd.DataFrame(rows).groupby(["dataset","model"]):
            for metric in ("MAE","RMSE","MAPE","R2"):
                for stat in ("mean","std"):np.testing.assert_allclose(summary.loc[(dataset,name),f"{metric}_{stat}"],getattr(g[metric],stat)(),atol=1e-12,rtol=0)
        dump(out/"artifact_verification.json",{"passed":True,"distinct_bases_per_dataset_seed":True,"sample_std_ddof":1,"summary_recomputed":True,"reports":reports})
        dump(out/"completion.json",{"complete":True,"datasets":cli.datasets,"seeds":SEEDS,"model_evaluations":len(rows),
            "fresh_base_trainings":len(cli.datasets)*3,"fresh_corrector_trainings":len(cli.datasets)*6})
    except Exception as exc:
        status["error"]=str(exc);dump(out/"run_status.json",status);LOG.exception("Other-battery ablation failed");raise
    LOG.info("Completed: %s",out);print(out,flush=True)


if __name__=="__main__":main()
