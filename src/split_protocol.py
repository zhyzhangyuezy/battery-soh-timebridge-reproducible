"""Ablate end-to-end db3 low-linear + detail-TimeBridge (not posthoc correction).

CS2_37 L64, H8/H16; same chronological 60/20/20 and shared backbone settings.
A original, B low-linear only, C low persistence + detail TB, D complete split,
E raw-linear + TB on history centered at its latest observation.
"""
from pathlib import Path
import argparse
import gc
import hashlib
import importlib.util
import json
import logging
import shutil
import sys
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch import nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"_tools/wavelet_deps"))
import pywt
REFERENCE=ROOT/"results/CS2_37_wavelet_L64/20261127_100457_447516"
LEVEL1_REFERENCE=ROOT/"results/CS2_37_haar_split_ablation_L64/20261127_103251_212746"
NAMES=("A-Original","B-LowLinearOnly","C-LowPersistence-DetailTB","D-db3Split","E-RawDualBranch")
COLORS=("#74808A","#D49936","#9675B8","#287AB5","#43A084")
LOG=logging.getLogger("db3_split_ablation")
MATRICES={}


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def dump(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")


def digest(model):
    return hashlib.sha256(b"".join(v.detach().cpu().numpy().tobytes() for v in model.state_dict().values())).hexdigest()


def db3_multilevel(x,levels):
    """Window-local db3 DWT + band-isolated IDWT, symmetric extension.

    Fixed linear maps match PyWavelets and preserve autograd through input.
    No fitted statistics, whole-lifetime filtering, or future labels are used.
    Returns reconstructed A_J, sum(D1..D_J), and individual D1..D_J.
    """
    length=x.shape[1]
    if x.ndim!=3 or not 1<=levels<=pywt.dwt_max_level(length,pywt.Wavelet("db3").dec_len):
        raise ValueError("db3 level exceeds recommended depth for supplied history")
    key=(length,levels,str(x.device),x.dtype)
    if key not in MATRICES:
        coeff=pywt.wavedec(np.eye(length),"db3",mode="symmetric",level=levels,axis=0)
        maps=[]
        # wavedec order is A_J,D_J,...,D1; exports use A_J,D1,...,D_J.
        for index in [0,*range(levels,0,-1)]:
            isolated=[np.zeros_like(c) for c in coeff]
            isolated[index]=coeff[index]
            reconstructed=pywt.waverec(isolated,"db3",mode="symmetric",axis=0)[:length]
            maps.append(torch.as_tensor(reconstructed,dtype=x.dtype,device=x.device))
        MATRICES[key]=torch.stack(maps)
    bands=torch.einsum("kts,bsc->kbtc",MATRICES[key],x)
    return bands[0],bands[1:].sum(0),list(bands[1:].unbind(0))


def verify_decomposition(length=64,levels=3):
    """Check actual band maps against independent direct PyWavelets calls."""
    rng=np.random.default_rng(2026)
    data=rng.normal(size=(3,length,11))
    x=torch.tensor(data,dtype=torch.float64,requires_grad=True)
    low,detail,bands=db3_multilevel(x,levels)
    coeff=pywt.wavedec(data,"db3",mode="symmetric",level=levels,axis=1)
    errors=[]
    for computed,index in zip([low,*bands],[0,*range(levels,0,-1)]):
        isolated=[np.zeros_like(c) for c in coeff];isolated[index]=coeff[index]
        expected=pywt.waverec(isolated,"db3",mode="symmetric",axis=1)[:,:length]
        error=float(np.max(np.abs(computed.detach().numpy()-expected)))
        if error>1e-10:raise ValueError("db3 band reconstruction differs from PyWavelets")
        errors.append(error)
    reconstruction_error=float((low+detail-x).detach().abs().max())
    if reconstruction_error>1e-10:raise ValueError("db3 bands do not sum to history")
    (low+detail).sum().backward()
    if not torch.allclose(x.grad,torch.ones_like(x),atol=1e-10,rtol=0):
        raise ValueError("db3 input gradient differs from identity reconstruction")
    return {"wavelet":"db3","levels":levels,"history_length":length,"boundary_mode":"symmetric",
        "filter_length":6,"recommended_max_level":pywt.dwt_max_level(length,6),"band_max_errors":errors,
        "reconstruction_max_error":reconstruction_error,"gradient_verified":True,
        "pywavelets_version":pywt.__version__}


class LowDetailModel(nn.Module):
    def __init__(self,config,factory,haar,mode):
        super().__init__()
        self.mode,self.haar,self.pred_len=mode,haar,config.pred_len
        self.backbone=factory(config)
        with torch.random.fork_rng(devices=[]):
            self.low_head=nn.Linear(config.seq_len,config.pred_len,bias=False)
            nn.init.zeros_(self.low_head.weight)
        if mode==NAMES[1]:
            # No unused TimeBridge parameters retained in the low-only model.
            self.backbone=None
        elif mode==NAMES[2]:
            # Retain the same initialization shape, but this head is not used.
            self.low_head.weight.requires_grad_(False)
        self.components=None

    def forward(self,x,x_mark_enc=None,x_dec=None,x_mark_dec=None,mask=None):
        low,detail=self.haar(x)
        if self.mode==NAMES[4]:
            # Alternative no-wavelet parameterization: learned linear full-level
            # forecast + forecast of changes relative to last observed values.
            signal=x
            anchor=x[:,-1:]
            detail=x-anchor
        else:
            signal=low
            anchor=low[:,-1:]
        if self.mode==NAMES[2]:
            low_pred=anchor.expand(-1,self.pred_len,-1)
        else:
            scale=signal.std(1,keepdim=True).detach().clamp_min(1e-5)
            low_pred=anchor+self.low_head(((signal-anchor)/scale).transpose(1,2)).transpose(1,2)*scale
        if self.mode==NAMES[1]:
            detail_pred=torch.zeros_like(low_pred)
        else:
            detail_pred=self.backbone(detail,x_mark_enc,None,None)
        self.components={"level_forecast":low_pred.detach(),"detail_or_change_forecast":detail_pred.detach()}
        return low_pred+detail_pred


def export(model,m,args,frame,horizon,folder,device):
    processor=m.TrainOnlyPreprocessor()
    values=processor.fit_transform(frame,int(len(frame)*.6))
    start=int(len(frame)*.8);mean,std=processor.mean[-1],processor.std[-1]
    rows=[];history_rows=[]
    model.eval()
    with torch.no_grad():
        for origin in range(start,len(frame),horizon):
            x=torch.from_numpy(values[origin-args.seq_len:origin].copy())[None].to(device)
            pred=model(x,None,None,None)[0,:,-1].cpu().numpy()
            comp={k:v[0,:,-1].cpu().numpy() for k,v in model.components.items()}
            low,_=model.haar(x)
            if model.mode!=NAMES[4]:
                approximation,_,bands=db3_multilevel(x,model.wavelet_levels)
                for j in range(args.seq_len):
                    history_row={"forecast_origin_row":origin,"historical_cycle":int(frame.cycle.iloc[origin-args.seq_len+j]),
                        "SOH_observed":float(x[0,j,-1].cpu()*std+mean),
                        f"SOH_A{model.wavelet_levels}":float(approximation[0,j,-1].cpu()*std+mean)}
                    for k,band in enumerate(bands,1):history_row[f"SOH_D{k}"]=float(band[0,j,-1].cpu()*std)
                    history_rows.append(history_row)
            anchor=float((x if model.mode==NAMES[4] else low)[0,-1,-1].cpu()*std+mean)
            for h in range(min(horizon,len(frame)-origin)):
                rows.append({"forecast_origin_row":origin,"last_observed_cycle":int(frame.cycle.iloc[origin-1]),
                    "cycle":int(frame.cycle.iloc[origin+h]),"horizon_step":h+1,
                    "SOH_true":float(frame.SOH.iloc[origin+h]),"SOH_anchor":anchor,
                    "SOH_level_forecast":float(comp["level_forecast"][h]*std+mean),
                    "SOH_detail_or_change":float(comp["detail_or_change_forecast"][h]*std),
                    "SOH_pred":float(pred[h]*std+mean)})
    data=pd.DataFrame(rows)
    data.to_csv(folder/"forecast_components.csv",index=False,encoding="utf-8-sig")
    if history_rows:
        pd.DataFrame(history_rows).to_csv(folder/"historical_wavelet_bands.csv",index=False,encoding="utf-8-sig")
    return data


def audit(table,frame,horizon):
    start=int(len(frame)*.8)
    origins=np.repeat(np.arange(start,len(frame),horizon),horizon)[:len(frame)-start]
    if (len(table)!=len(frame)-start or not np.array_equal(table.cycle,frame.cycle.iloc[start:])
        or not np.allclose(table.SOH_true,frame.SOH.iloc[start:],rtol=0,atol=1e-10)
        or not np.array_equal(table.forecast_origin_row,origins) or not np.isfinite(table.SOH_pred).all()):
        raise ValueError("Prediction protocol mismatch")


def reused_checkpoint(checkpoint,params,frame,processor):
    if (checkpoint["parameters"]!=params or checkpoint["train_end"]!=int(len(frame)*.6)
        or checkpoint["validation_end"]!=int(len(frame)*.8)):
        raise ValueError("Reference parameters or splits differ")
    for key in ("fill","mean","std"):
        if not np.allclose(checkpoint["preprocessing"][key],processor.state()[key],rtol=0,atol=1e-10):
            raise ValueError("Preprocessing statistics differ")


def contrasts(rows,output,levels=1):
    table=pd.DataFrame(rows);results=[]
    for h,g in table.groupby("horizon"):
        ix=g.set_index("model")
        pairs=((NAMES[3],NAMES[0],"complete_vs_original"),
               (NAMES[3],NAMES[1],"detail_branch_added"),
               (NAMES[3],NAMES[2],"learned_low_vs_persistence"),
               (NAMES[3],NAMES[4],"wavelet_vs_raw_dual_branch"))
        for treatment,control,label in pairs:
            if treatment not in ix.index or control not in ix.index:continue
            a,b=ix.loc[treatment],ix.loc[control]
            results.append({"horizon":h,"contrast":label,"treatment":treatment,"control":control,
                "MAE_change":float(a.MAE-b.MAE),"MAE_reduction_percent":float(100*(1-a.MAE/b.MAE)),
                "RMSE_change":float(a.RMSE-b.RMSE),"MAPE_change":float(a.MAPE-b.MAPE)})
    pd.DataFrame(results).to_csv(output/"ablation_effects.csv",index=False,encoding="utf-8-sig")
    lines=[f"# db3 level-{levels} low-linear + detail-TimeBridge ablation","",
        "CS2_37, L64, H8/16; chronological 60/20/20; seed2026; shared parameters; no DBO/GRN/error gate.",
        "D is end-to-end db3-Split, not the frozen-base residual correction model.",
        f"Prediction is low(A{levels}) forecast plus TimeBridge(sum of D1..D{levels}) forecast.",
        "Models may be reused after checkpoint audits; provenance is recorded per model.","",
        "| H | Model | MAE | RMSE | MAPE | R2 | Best epoch |",
        "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['horizon']} | {r['model']} | {r['MAE']:.6f} | {r['RMSE']:.6f} | {r['MAPE']:.6f} | {r['R2']:.6f} | {r['best_epoch']} |")
    lines.extend(["","B has no detail predictor. C keeps the final low value to preserve absolute SOH level.",
        "E feeds raw history to the linear path and history-last_observation to TimeBridge, adding absolute level once.",
        "E/D have equal parameter counts but different output parameterization; this is an alternative-structure control.",
        "Only final measured SOH MSE supervises components; forecasts are not a uniquely identified physical decomposition.",
        "db3 uses symmetric extension within each observed window; reconstructed bands sum to historical inputs.",
        "Decomposition operates on accepted record index, not guaranteed uniform physical cycles.",
        "One seed and a repeatedly inspected battery/test split: exploratory findings only."])
    (output/"summary.md").write_text("\n".join(lines),encoding="utf-8")


def performance_plot(rows,output):
    data=pd.DataFrame(rows);horizons=sorted(data.horizon.unique())
    fig,axes=plt.subplots(2,2,figsize=(14,9))
    x=np.arange(len(horizons));width=.15
    for ax,metric in zip(axes.flat,("MAE","RMSE","MAPE","R2")):
        finite=[]
        for j,(name,color) in enumerate(zip(NAMES,COLORS)):
            sub=data[data.model.eq(name)].set_index("horizon")
            values=[float(sub.loc[h,metric]) if h in sub.index else np.nan for h in horizons]
            finite.extend(v for v in values if np.isfinite(v))
            bars=ax.bar(x+(j-2)*width,values,width=.145,label=name,color=color)
            ax.bar_label(bars,labels=[f"{v:.6f}" if np.isfinite(v) else "" for v in values],
                padding=4,fontsize=8,rotation=35)
        ax.set(title=metric,xlabel="Forecast steps",xticks=x,xticklabels=horizons)
        if finite:
            lo,hi=min(0.,min(finite)),max(0.,max(finite));span=max(hi-lo,.001)
            ax.set_ylim(lo-.12*span if lo<0 else 0,hi+.27*span)
        ax.grid(axis="y",alpha=.16);ax.set_axisbelow(True)
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc="upper center",ncol=3,frameon=False)
    fig.tight_layout(rect=(0,0,1,.92))
    fig.savefig(output/"model_performance.png",dpi=220);plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference",type=Path,default=REFERENCE)
    parser.add_argument("--output-root",type=Path,default=None)
    parser.add_argument("--levels",type=int,choices=(3,),default=3)
    parser.add_argument("--level1-reference",type=Path,default=LEVEL1_REFERENCE)
    parser.add_argument("--horizons",type=int,nargs="+",choices=(8,16),default=[8,16])
    parser.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    cli=parser.parse_args()
    if len(set(cli.horizons))!=len(cli.horizons):parser.error("Repeated horizons")
    if cli.device=="cuda" and not torch.cuda.is_available():parser.error("CUDA unavailable")
    device=torch.device("cuda" if cli.device=="auto" and torch.cuda.is_available() else "cpu" if cli.device=="auto" else cli.device)
    source=cli.reference/"timebridge_backbone.py"
    m=load("db3_split_base",source)
    prior=load("db3_split_prior",cli.reference/"run_cs2_wavelet_timebridge.py")
    prior.MODELS=NAMES;prior.COLORS=COLORS
    cfg=json.loads((cli.reference/"run_config.json").read_text(encoding="utf-8"))
    params=cfg["parameters"]
    if params["seq_len"]!=64:raise ValueError("Expected L64 reference")
    args=SimpleNamespace(**{**cfg["arguments"],**params,"device":str(device)})
    frame=pd.read_csv(cli.reference/"health_factors.csv")
    if cli.levels>1:
        level1_cfg=json.loads((cli.level1_reference/"run_config.json").read_text(encoding="utf-8"))
        level1_frame=pd.read_csv(cli.level1_reference/"health_factors.csv")
        columns=["cycle",*m.FEATURES,"SOH"]
        if level1_cfg["parameters"]!=params or len(frame)!=len(level1_frame) or not np.allclose(
            frame[columns].to_numpy(float),level1_frame[columns].to_numpy(float),
            rtol=1e-8,atol=1e-10,equal_nan=True):
            raise ValueError("Level1 comparison uses different parameters or data")
        for key in ("seed","epochs","patience","weight_decay"):
            if level1_cfg["arguments"][key]!=getattr(args,key):
                raise ValueError(f"Level1 training setting differs: {key}")
    processor=m.TrainOnlyPreprocessor();values=processor.fit_transform(frame,int(len(frame)*.6))
    output_root=cli.output_root or ROOT/"results/CS2_37_db3_level3_split_ablation_L64"
    output=output_root/datetime.now().strftime("%Y%m%d_%H%M%S_%f");output.mkdir(parents=True)
    logging.basicConfig(level=logging.INFO,format="%(asctime)s | %(message)s",
        handlers=[logging.StreamHandler(),logging.FileHandler(output/"run.log",encoding="utf-8")])
    torch.set_num_threads(2);plt.rcParams["font.sans-serif"]=["DejaVu Sans"]
    dump(output/"run_config.json",{"reference":str(cli.reference),"parameters":params,"arguments":vars(args),
        "horizons":cli.horizons,"models":NAMES,"split":[.6,.2,.2],"train_end":int(len(frame)*.6),
        "validation_end":int(len(frame)*.8),"wavelet":f"db3 level{cli.levels} reconstructed A{cli.levels}/sum(D1..D{cli.levels}), history only",
        "wavelet_family":"db3","boundary_mode":"symmetric","pywavelets_version":pywt.__version__,
        "wavelet_levels":cli.levels,"detail_handling":"sum reconstructed historical details before one TimeBridge; not independent predictors per band",
        "level1_reference":str(cli.level1_reference),
        "training":"end-to-end final measured SOH MSE, validation-only checkpoint selection",
        "baseline":"A raw TimeBridge and E no-wavelet dual branch reused after checkpoint/data audits",
        "C":"last reconstructed low value persisted plus learned detail TimeBridge",
        "E":"raw linear full-level forecast plus TimeBridge forecast of history-last_observation",
        "new_DBO":False,"GRN":False,"adaptive_patch":False,"error_gate":False,"MAPE":"ratio",
        "interpolation":"plot only","source_sha256":hashlib.sha256(source.read_bytes()).hexdigest()})
    frame.to_csv(output/"health_factors.csv",index=False,encoding="utf-8-sig")
    dump(output/"decomposition_verification.json",verify_decomposition())
    for file in (Path(__file__),source,cli.reference/"run_cs2_wavelet_timebridge.py"):
        shutil.copy2(file,output/file.name)
    original_factory=m.build_model
    def factory(name,config):
        if name in NAMES[1:]:
            config.wavelet_levels=getattr(config,"wavelet_levels",cli.levels)
            config.wavelet_family="db3"
            selected_levels=config.wavelet_levels
            def decompose(x):
                low,detail,_=db3_multilevel(x,selected_levels)
                return low,detail
            model=LowDetailModel(config,m.build_plain_timebridge,decompose,name)
            model.wavelet_levels=selected_levels
            return model
        return original_factory(name,config)
    m.build_model=factory
    rows,status,verification=[],{},[]
    LOG.info("Output: %s",output)
    try:
        for horizon in cli.horizons:
            folder=output/f"horizon_{horizon:02d}";folder.mkdir()
            # Reproduce pretrained no-wavelet A/E predictions before reuse.
            source_a=Path(cfg["reference"])/f"horizon_{horizon:02d}/Original-L64"
            reference_info={NAMES[0]:source_a}
            reference_info[NAMES[4]]=cli.level1_reference/f"horizon_{horizon:02d}"/NAMES[4]
            tables={};matched=[]
            for name in NAMES:
                dest=folder/name;dest.mkdir()
                key=f"H{horizon}:{name}";status[key]="processing";dump(output/"run_status.json",status)
                if name in reference_info:
                    source_folder=reference_info[name]
                    ckpt=torch.load(source_folder/"best_model.pt",map_location="cpu",weights_only=True)
                    reused_checkpoint(ckpt,params,frame,processor)
                    config=SimpleNamespace(**ckpt["model_config"])
                    model=m.build_plain_timebridge(config) if name==NAMES[0] else factory(name,config)
                    model.load_state_dict(ckpt["model_state_dict"]);model.to(device).eval()
                    pred,origins=m.forecast_blocks(model,values,64,horizon,int(len(frame)*.8),len(frame),device)
                    pred=pred*processor.std[-1]+processor.mean[-1]
                    table=pd.read_csv(source_folder/"test_predictions.csv");audit(table,frame,horizon)
                    if not np.allclose(pred,table.SOH_pred,atol=1e-6):raise ValueError("Reference checkpoint reproduction failed")
                    old=json.loads((source_folder/"metrics.json").read_text(encoding="utf-8"))
                    result={k:old[k] for k in ("best_epoch","validation_rmse","trainable_parameters")}
                    provenance="audited_reference"
                    dump(dest/"source.json",{"source":str(source_folder),"checkpoint_reproduced":True})
                    matched.append(name)
                else:
                    LOG.info("Training H=%d %s",horizon,name)
                    result=m.fit_model(frame,name,args,train_end=int(len(frame)*.6),val_end=int(len(frame)*.8),
                        test_end=len(frame),horizon=horizon,max_epochs=args.epochs,patience=args.patience,output=dest)
                    pred=np.asarray(result.pop("pred"),float);origins=np.asarray(result.pop("forecast_origins"),int)
                    start=int(len(frame)*.8)
                    table=pd.DataFrame({"cycle":frame.cycle.iloc[start:].to_numpy(int),
                        "SOH_true":frame.SOH.iloc[start:].to_numpy(float),"SOH_pred":pred,
                        "forecast_origin_row":origins,"last_observed_cycle":frame.cycle.to_numpy(int)[origins-1],
                        "horizon_step":np.arange(start,len(frame))-origins+1})
                    ckpt=torch.load(dest/"best_model.pt",map_location="cpu",weights_only=True)
                    model=factory(name,SimpleNamespace(**ckpt["model_config"]))
                    model.load_state_dict(ckpt["model_state_dict"]);model.to(device).eval()
                    provenance="new_training"
                audit(table,frame,horizon)
                table.to_csv(dest/"test_predictions.csv",index=False,encoding="utf-8-sig")
                if name!=NAMES[0]:
                    comp=export(model,m,args,frame,horizon,dest,device)
                    if not np.allclose(comp.SOH_pred,table.SOH_pred,atol=1e-6):raise ValueError("Export prediction differs")
                    if not np.allclose(comp.SOH_level_forecast+comp.SOH_detail_or_change,table.SOH_pred,atol=1e-6):
                        raise ValueError("Component sum differs")
                    if name==NAMES[1] and not np.allclose(comp.SOH_detail_or_change,0.,atol=1e-10):
                        raise ValueError("Low-only unexpectedly has details")
                    if name==NAMES[2] and not np.allclose(comp.SOH_level_forecast,comp.SOH_anchor,atol=1e-6):
                        raise ValueError("Persistence branch changed its low forecast")
                row={"horizon":horizon,"model":name,"source":provenance,"test_points":len(table),
                    **m.metrics(table.SOH_true,table.SOH_pred),**result,
                    "allocated_parameters":sum(p.numel() for p in model.parameters())}
                rows.append(row);tables[name]=table;dump(dest/"metrics.json",row)
                pd.DataFrame([{"horizon_step":int(step),"points":len(g),**m.metrics(g.SOH_true,g.SOH_pred)}
                    for step,g in table.groupby("horizon_step")]).to_csv(dest/"metrics_by_lead.csv",index=False)
                pd.DataFrame(rows).to_csv(output/"comparison.csv",index=False,encoding="utf-8-sig")
                contrasts(rows,output,cli.levels);performance_plot(rows,output)
                status[key]="complete";dump(output/"run_status.json",status)
                LOG.info("H=%d %s MAE=%.6f RMSE=%.6f MAPE=%.6f best=%d",horizon,name,row["MAE"],row["RMSE"],row["MAPE"],row["best_epoch"])
                del model;gc.collect()
                if torch.cuda.is_available():torch.cuda.empty_cache()
            local=pd.DataFrame(rows);local=local[local.horizon.eq(horizon)].set_index("model")
            if local.loc[NAMES[3],"allocated_parameters"]!=local.loc[NAMES[4],"allocated_parameters"]:
                raise ValueError("D/E parameter counts differ")
            prior.plots(frame,rows,tables,output,horizon)
            performance_plot(rows,output)
            verification.append({"horizon":horizon,"reproduced_references":matched,
                "measured_targets_and_origins_verified":True,"component_sums_verified":True,
                "C_level_persistence_verified":True,"B_zero_detail_verified":True,"D_E_parameter_counts_equal":True})
        dump(output/"completion.json",{"complete":True,"new_trainings":3*len(cli.horizons),
            "reused_models":2*len(cli.horizons),"verification":verification})
    except Exception as exc:
        status["error"]=str(exc);dump(output/"run_status.json",status);LOG.exception("db3 split ablation failed");raise
    LOG.info("Completed: %s",output);print(output,flush=True)


if __name__=="__main__":main()
