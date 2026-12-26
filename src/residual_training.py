"""CS2_37 frozen TimeBridge + small MLP out-of-sample residual corrector.

L32/L64, direct H4/H8/H12/H16. Chronological 50/10/10/10/20: base fit/select,
MLP fit/select, final test. No DBO, wavelet, GRN, trend, or online fitting.
"""
from pathlib import Path
import argparse
import gc
import hashlib
import importlib.util
import json
import logging
import random
import shutil
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader,TensorDataset
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
REFERENCE=ROOT/"results/CS2_37_wavelet_L64/20261127_100457_447516"
NAMES=("TimeBridge","TimeBridge-MLP")
COLORS=("#75808B","#247CB4")
LOG=logging.getLogger("timebridge_mlp")


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def dump(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")


def digest(model):
    return hashlib.sha256(b"".join(v.detach().cpu().numpy().tobytes() for v in model.state_dict().values())).hexdigest()


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False


def performance_plot(rows,output,names=NAMES,colors=COLORS):
    """Keep the legend outside the axes so it never covers metric labels."""
    data=pd.DataFrame(rows);horizons=sorted(data.horizon.unique());x=np.arange(len(horizons))
    fig,axes=plt.subplots(2,2,figsize=(14,9));width=.8/len(names)
    for ax,metric in zip(axes.flat,("MAE","RMSE","MAPE","R2")):
        finite=[]
        for j,(name,color) in enumerate(zip(names,colors)):
            sub=data[data.model.eq(name)].set_index("horizon")
            values=[float(sub.loc[h,metric]) if h in sub.index else np.nan for h in horizons]
            finite.extend(v for v in values if np.isfinite(v))
            bars=ax.bar(x+(j-(len(names)-1)/2)*width,values,width=.95*width,label=name,color=color)
            ax.bar_label(bars,labels=[f"{v:.6f}" if np.isfinite(v) else "" for v in values],padding=4,fontsize=8,rotation=35)
        ax.set(title=metric,xlabel="Forecast steps",xticks=x,xticklabels=horizons)
        if finite:
            lo,hi=min(0.,min(finite)),max(0.,max(finite));span=max(hi-lo,.001)
            ax.set_ylim(lo-.12*span if lo<0 else 0,hi+.27*span)
        ax.grid(axis="y",alpha=.16);ax.set_axisbelow(True)
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc="upper center",ncol=len(names),frameon=False)
    fig.tight_layout(rect=(0,0,1,.94));fig.savefig(output/"model_performance.png",dpi=220);plt.close(fig)


class ResidualMLP(nn.Module):
    """Historical group averages + last levels/std + base forecast.

    Only observed history is summarized. Input is in base-training scaler
    coordinates. One hidden layer (32 units) predicts all H level corrections.
    Shared forecast head weights are NOT cumulative increments.
    """
    def __init__(self,history,channels,horizon,hidden=32,dropout=.1,*,soh_lags=(),history_groups=8,
                 extra_inputs=0):
        super().__init__()
        if history_groups < 1 or history % history_groups:
            raise ValueError("History must be divisible by a positive group count")
        self.history,self.channels,self.horizon=history,channels,horizon
        self.history_groups = history_groups
        self.soh_lags = tuple(soh_lags)
        if any(lag < 1 or lag >= history for lag in self.soh_lags):
            raise ValueError("SOH lags must fall within the observed history")
        inputs = (history_groups + 2) * channels + horizon + len(self.soh_lags) + extra_inputs
        self.net=nn.Sequential(nn.Linear(inputs,hidden),nn.GELU(),
            nn.Dropout(dropout),nn.Linear(hidden,horizon))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)

    def input_features(self,x,base):
        last=x[:,-1,:]
        centered=x-last[:,None,:]
        groups = self.history_groups
        pooled = centered.reshape(len(x), groups, self.history // groups, self.channels).mean(2).flatten(1)
        features=torch.cat((pooled,last,x.std(1,unbiased=False),base-last[:,-1:]),dim=-1)
        if self.soh_lags:
            previous_soh = x[:, [-1-lag for lag in self.soh_lags], -1]
            features = torch.cat((features, last[:, -1:] - previous_soh), dim=-1)
        return features

    def forward(self,x,base):
        return self.net(self.input_features(x,base))


def forecast_origins(model,values,origins,history,device,base_input_transform=None):
    model.eval();result=[]
    with torch.no_grad():
        for start in range(0,len(origins),64):
            selected=origins[start:start+64]
            windows=np.stack([values[o-history:o] for o in selected])
            if base_input_transform is not None:windows=base_input_transform(windows,selected)
            x=torch.from_numpy(windows).to(device)
            result.append(model(x,None,None,None)[:,:,-1].cpu().numpy())
    return np.concatenate(result)


def build_samples(values,origins,history,horizon,base_predictions,end):
    x=np.stack([values[o-history:o] for o in origins])
    y=np.zeros((len(origins),horizon),np.float32)
    mask=np.zeros_like(y)
    records=[]
    for i,o in enumerate(origins):
        take=min(horizon,end-o)
        y[i,:take]=values[o:o+take,-1];mask[i,:take]=1
        for step in range(take):
            records.append({"forecast_origin_row":int(o),"last_input_row":int(o-1),
                "target_row":int(o+step),"horizon_step":step+1,
                "SOH_true_scaled":float(y[i,step]),"base_prediction_scaled":float(base_predictions[i,step]),
                "residual_target_scaled":float(y[i,step]-base_predictions[i,step])})
    return x,y,mask,pd.DataFrame(records)


def train_corrector(base,values,args,horizon,bounds,folder,device,model_factory=None,input_transform=None,loss_name="mse",base_input_transform=None):
    if loss_name not in ("mse","huber"):raise ValueError("Expected MSE or Huber training loss")
    _,base_select,fit_end,select_end=bounds
    history=args.seq_len
    origins=np.arange(base_select,fit_end-horizon+1)
    val_origins=np.arange(fit_end,select_end,horizon)
    if len(origins)==0:raise ValueError("Insufficient residual training rows")
    btrain=forecast_origins(base,values,origins,history,device,base_input_transform)
    bval=forecast_origins(base,values,val_origins,history,device,base_input_transform)
    x,y,mask,records=build_samples(values,origins,history,horizon,btrain,fit_end)
    vx,vy,vmask,val_records=build_samples(values,val_origins,history,horizon,bval,select_end)
    huber_delta=max(float(np.quantile(np.abs(y-btrain),.75)),1e-3) if loss_name=="huber" else None
    if input_transform is not None:
        x=input_transform(x,origins)
        vx=input_transform(vx,val_origins)
    assert records.target_row.min()>=base_select and records.target_row.max()<fit_end
    assert val_records.target_row.min()>=fit_end and val_records.target_row.max()<select_end
    records.to_csv(folder/"residual_training_samples.csv",index=False)
    val_records.to_csv(folder/"residual_validation_samples.csv",index=False)
    seed_all(args.seed)
    constructor=ResidualMLP if model_factory is None else model_factory
    mlp=constructor(history,x.shape[-1],horizon).to(device)
    vx,vb,vy,vmask=[torch.from_numpy(a).to(device) for a in (vx,bval,vy,vmask)]
    loader=DataLoader(TensorDataset(torch.from_numpy(x),torch.from_numpy(btrain),torch.from_numpy(y-btrain)),
        batch_size=args.batch_size,shuffle=True,num_workers=0,generator=torch.Generator().manual_seed(args.seed))
    opt=torch.optim.AdamW(mlp.parameters(),lr=args.learning_rate,weight_decay=args.weight_decay)

    def validation():
        mlp.eval()
        with torch.no_grad():
            error=vb+mlp(vx,vb)-vy
            return float((error.square()*vmask).sum()/vmask.sum())

    best=validation();best_epoch=0;stale=0
    state={k:v.detach().cpu().clone() for k,v in mlp.state_dict().items()}
    # Epoch zero is an explicit uncorrected validation fallback, not test selection.
    records=[{"epoch":0,"train_residual_mse":None,"validation_mse":best}]
    if loss_name=="huber":records[0]["train_huber_objective"]=None
    for epoch in range(1,args.epochs+1):
        mlp.train();total,count=0.,0
        for batch,bpred,residual in loader:
            batch,bpred,residual=batch.to(device),bpred.to(device),residual.to(device)
            opt.zero_grad(set_to_none=True)
            predicted_residual=mlp(batch,bpred)
            loss=(predicted_residual-residual).square().mean() if loss_name=="mse" else (
                2*nn.functional.huber_loss(predicted_residual,residual,delta=huber_delta))
            if not torch.isfinite(loss):raise FloatingPointError("Nonfinite residual loss")
            loss.backward();nn.utils.clip_grad_norm_(mlp.parameters(),1.);opt.step()
            total+=loss.item()*len(batch);count+=len(batch)
        val=validation()
        record={"epoch":epoch,"train_residual_mse":total/count if loss_name=="mse" else None,"validation_mse":val}
        if loss_name=="huber":record["train_huber_objective"]=total/count
        records.append(record)
        if np.isfinite(val) and val<best:
            best,best_epoch,stale=val,epoch,0
            state={k:v.detach().cpu().clone() for k,v in mlp.state_dict().items()}
        else:stale+=1
        if epoch==1 or epoch%10==0 or stale>=args.patience:
            LOG.info("MLP H=%d epoch=%d val=%.6f best=%d",horizon,epoch,val,best_epoch)
        if stale>=args.patience:break
    mlp.load_state_dict(state);mlp.eval()
    checkpoint={"model_state_dict":state,"history":history,"channels":x.shape[-1],"horizon":horizon,
        "hidden":32,"dropout":.1,"best_epoch":best_epoch,"best_validation_mse":best,
        "base_fit_end":bounds[0],"base_selection_end":base_select,
        "residual_fit_rows":[base_select,fit_end],"residual_selection_rows":[fit_end,select_end],
        "base_frozen":True,"no_online_updates":True}
    if loss_name=="huber":checkpoint.update({"training_loss":"2*Huber","huber_delta_scaled":huber_delta,
        "delta_rule":"75th percentile of absolute residual targets in residual fit only"})
    torch.save(checkpoint,folder/"best_corrector.pt")
    pd.DataFrame(records).to_csv(folder/"training_history.csv",index=False)
    info={"best_epoch":best_epoch,"validation_rmse_scaled":float(np.sqrt(best)),
        "trainable_parameters":sum(p.numel() for p in mlp.parameters())}
    if loss_name=="huber":info["huber_delta_scaled"]=huber_delta
    return mlp,info


def evaluate(base,mlp,values,frame,horizon,start,processor,device,input_transform=None,base_input_transform=None):
    history=mlp.history
    origins=np.arange(start,len(frame),horizon)
    base_pred=forecast_origins(base,values,origins,history,device,base_input_transform)
    items={name:[] for name in NAMES};components=[]
    std,mean=processor.std[-1],processor.mean[-1]
    with torch.no_grad():
        for i,o in enumerate(origins):
            window=values[o-history:o].copy()[None]
            if input_transform is not None:window=input_transform(window,np.asarray([o]))
            x=torch.from_numpy(window).to(device)
            b=torch.from_numpy(base_pred[i].copy())[None].to(device)
            residual=mlp(x,b)[0].cpu().numpy()
            for h in range(min(horizon,len(frame)-o)):
                common={"forecast_origin_row":int(o),"last_observed_cycle":int(frame.cycle.iloc[o-1]),
                    "cycle":int(frame.cycle.iloc[o+h]),"horizon_step":h+1,"SOH_true":float(frame.SOH.iloc[o+h])}
                bsoh=float(base_pred[i,h]*std+mean);rsoh=float(residual[h]*std)
                for name,pred in zip(NAMES,(bsoh,bsoh+rsoh)):
                    items[name].append({**common,"SOH_pred":pred})
                components.append({**common,"base_SOH":bsoh,"MLP_residual_SOH":rsoh,"final_SOH":bsoh+rsoh})
    return {name:pd.DataFrame(records) for name,records in items.items()},pd.DataFrame(components)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference",type=Path,default=REFERENCE)
    parser.add_argument("--output-root",type=Path,default=None)
    parser.add_argument("--history",type=int,choices=(32,64),default=64)
    parser.add_argument("--horizons",type=int,nargs="+",choices=(4,8,12,16),default=[4,8,12])
    parser.add_argument("--reuse-reference",type=Path,default=None,
        help="Reuse matching existing horizons after settings and prediction audits")
    parser.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    cli=parser.parse_args()
    if len(set(cli.horizons))!=len(cli.horizons):parser.error("Duplicate horizons")
    if cli.device=="cuda" and not torch.cuda.is_available():parser.error("CUDA unavailable")
    device=torch.device("cuda" if cli.device=="auto" and torch.cuda.is_available() else "cpu" if cli.device=="auto" else cli.device)
    m=load("mlp_base",cli.reference/"timebridge_backbone.py")
    plotter=load("mlp_plotter",cli.reference/"run_cs2_wavelet_timebridge.py")
    plotter.MODELS=NAMES;plotter.COLORS=COLORS
    cfg=json.loads((cli.reference/"run_config.json").read_text(encoding="utf-8"))
    params={**cfg["parameters"],"seq_len":cli.history}
    args=SimpleNamespace(**{**cfg["arguments"],**params,"device":str(device)})
    frame=pd.read_csv(cli.reference/"health_factors.csv")
    if not np.isfinite(frame.SOH).all() or not np.all(np.diff(frame.cycle)>0):raise ValueError("Invalid measured labels")
    bounds=[int(len(frame)*p) for p in (.5,.6,.7,.8)]
    output_root=cli.output_root or ROOT/f"results/CS2_37_timebridge_mlp_residual_L{cli.history}"
    output=output_root/datetime.now().strftime("%Y%m%d_%H%M%S_%f");output.mkdir(parents=True)
    logging.basicConfig(level=logging.INFO,format="%(asctime)s | %(message)s",
        handlers=[logging.StreamHandler(),logging.FileHandler(output/"run.log",encoding="utf-8")])
    torch.set_num_threads(2)
    dump(output/"run_config.json",{"models":NAMES,"horizons":cli.horizons,"parameters":params,
        "arguments":vars(args),"reference":str(cli.reference),"bounds":bounds,"seed":args.seed,
        "split":[.5,.1,.1,.1,.2],"history":cli.history,"MLP":{"hidden":32,"dropout":.1,"temporal_bins":8},
        "base_frozen":True,"residual_training":"sample out of base fit and base selection",
        "test_model_updates":False,"MAPE":"ratio","truth_interpolation":"plot only","new_DBO":False})
    frame.to_csv(output/"health_factors.csv",index=False,encoding="utf-8-sig")
    for path in (Path(__file__),cli.reference/"timebridge_backbone.py",cli.reference/"run_cs2_wavelet_timebridge.py"):
        shutil.copy2(path,output/path.name)
    processor=m.TrainOnlyPreprocessor();values=processor.fit_transform(frame,bounds[0])
    if cli.reuse_reference is not None:
        old_cfg=json.loads((cli.reuse_reference/"run_config.json").read_text(encoding="utf-8"))
        old_frame=pd.read_csv(cli.reuse_reference/"health_factors.csv")
        if old_cfg["parameters"]!=params or old_cfg["bounds"]!=bounds:
            raise ValueError("Reuse parameters or split differ")
        for key in ("seed","epochs","patience","weight_decay"):
            if old_cfg["arguments"][key]!=getattr(args,key):raise ValueError(f"Reuse setting differs: {key}")
        np.testing.assert_allclose(old_frame[["cycle",*m.FEATURES,"SOH"]],frame[["cycle",*m.FEATURES,"SOH"]],
            atol=1e-10,rtol=0,equal_nan=True)
        dump(output/"reuse_reference.json",{"reference":str(cli.reuse_reference)})
    rows=[];status={};checks=[]
    trained,reused=0,0
    LOG.info("Output: %s; boundaries: %s",output,bounds)
    try:
        for h in cli.horizons:
            folder=output/f"horizon_{h:02d}";folder.mkdir()
            for name in NAMES:(folder/name).mkdir()
            old_folder=cli.reuse_reference/f"horizon_{h:02d}" if cli.reuse_reference is not None else None
            reuse=old_folder is not None and (old_folder/NAMES[0]/"best_model.pt").is_file() and (old_folder/NAMES[1]/"best_corrector.pt").is_file()
            if reuse:
                LOG.info("Reusing matched base/plain MLP H=%d",h)
                for name in NAMES:
                    shutil.copytree(old_folder/name,folder/name,dirs_exist_ok=True)
                    dump(folder/name/"source.json",{"reference":str(old_folder/name)})
                base_info=json.loads((old_folder/NAMES[0]/"metrics.json").read_text(encoding="utf-8"))
            else:
                status[f"H{h}"]="training_base";dump(output/"run_status.json",status)
                LOG.info("Training original TimeBridge H=%d",h)
                base_info=m.fit_model(frame,"TimeBridge-Original",args,train_end=bounds[0],val_end=bounds[1],
                    test_end=bounds[1]+1,horizon=h,max_epochs=args.epochs,patience=args.patience,output=folder/NAMES[0])
            ckpt=torch.load(folder/NAMES[0]/"best_model.pt",map_location="cpu",weights_only=True)
            base=m.build_plain_timebridge(SimpleNamespace(**ckpt["model_config"]))
            base.load_state_dict(ckpt["model_state_dict"]);base.to(device).eval()
            for p in base.parameters():p.requires_grad_(False)
            before=digest(base)
            if reuse:
                cckpt=torch.load(folder/NAMES[1]/"best_corrector.pt",map_location="cpu",weights_only=True)
                if cckpt["history"]!=args.seq_len or cckpt["residual_fit_rows"]!=bounds[1:3] or cckpt["residual_selection_rows"]!=bounds[2:4]:
                    raise ValueError("Reused MLP protocol differs")
                mlp=ResidualMLP(args.seq_len,values.shape[1],h,cckpt["hidden"],cckpt["dropout"])
                mlp.load_state_dict(cckpt["model_state_dict"]);mlp.to(device).eval()
                old_info=json.loads((old_folder/NAMES[1]/"metrics.json").read_text(encoding="utf-8"))
                info={k:old_info[k] for k in ("best_epoch","validation_rmse_scaled","trainable_parameters")}
                reused+=1
            else:
                status[f"H{h}"]="training_MLP";dump(output/"run_status.json",status)
                mlp,info=train_corrector(base,values,args,h,bounds,folder/NAMES[1],device)
                trained+=1
            mlp_before=digest(mlp)
            tables,comp=evaluate(base,mlp,values,frame,h,bounds[-1],processor,device)
            assert before==digest(base) and mlp_before==digest(mlp)
            comp.to_csv(folder/"forecast_components.csv",index=False,encoding="utf-8-sig")
            for name,table in tables.items():
                if reuse:
                    previous=pd.read_csv(old_folder/name/"test_predictions.csv")
                    np.testing.assert_array_equal(table.cycle,previous.cycle)
                    np.testing.assert_allclose(table.SOH_pred,previous.SOH_pred,atol=1e-6,rtol=0)
                start=bounds[-1]
                np.testing.assert_array_equal(table.cycle,frame.cycle.iloc[start:])
                np.testing.assert_allclose(table.SOH_true,frame.SOH.iloc[start:],atol=1e-10,rtol=0)
                np.testing.assert_array_equal(table.forecast_origin_row,np.repeat(np.arange(start,len(frame),h),h)[:len(table)])
                detail=info if name==NAMES[1] else {k:base_info[k] for k in ("best_epoch","trainable_parameters")}
                row={"horizon":h,"model":name,"source":"audited_reference" if reuse else "new_training",
                    "test_points":len(table),**m.metrics(table.SOH_true,table.SOH_pred),**detail}
                rows.append(row);dump(folder/name/"metrics.json",row)
                table.to_csv(folder/name/"test_predictions.csv",index=False,encoding="utf-8-sig")
                pd.DataFrame([{"horizon_step":int(step),"points":len(g),**m.metrics(g.SOH_true,g.SOH_pred)}
                    for step,g in table.groupby("horizon_step")]).to_csv(folder/name/"metrics_by_lead.csv",index=False)
                LOG.info("H=%d %s MAE=%.6f RMSE=%.6f MAPE=%.6f",h,name,row["MAE"],row["RMSE"],row["MAPE"])
            check={"horizon":h,"base_unchanged":True,"MLP_unchanged_during_test":True,
                "base_hash":before,"MLP_hash":mlp_before,"measured_labels_and_origins_verified":True}
            checks.append(check);dump(folder/"frozen_verification.json",check)
            pd.DataFrame(rows).to_csv(output/"comparison.csv",index=False,encoding="utf-8-sig")
            plotter.plots(frame,rows,tables,output,h)
            performance_plot(rows,output)
            status[f"H{h}"]="complete";dump(output/"run_status.json",status)
            del base,mlp;gc.collect()
            if torch.cuda.is_available():torch.cuda.empty_cache()
        dump(output/"completion.json",{"complete":True,"base_trainings":trained,
            "MLP_trainings":trained,"reused_horizon_pairs":reused,"verification":checks})
    except Exception as exc:
        status["error"]=str(exc);dump(output/"run_status.json",status);LOG.exception("MLP experiment failed");raise
    LOG.info("Completed: %s",output);print(output,flush=True)


if __name__=="__main__":main()
