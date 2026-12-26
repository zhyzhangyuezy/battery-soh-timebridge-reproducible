"""Add window-local db3 features to the input of a frozen-base residual MLP.

Reuse audited TimeBridge/plain-MLP checkpoints from the 50/10/10/10/20 run.
Only train one new wavelet MLP per horizon, L32/L64 H4/H8/H12/H16, no DBO/online updates.
"""
from pathlib import Path
import argparse
import gc
import json
import logging
import shutil
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch import nn

from residual_training import load,dump,digest,train_corrector,evaluate,performance_plot
from split_protocol import db3_multilevel,verify_decomposition

ROOT=Path(__file__).resolve().parents[1]
REFERENCE=ROOT/"results/CS2_37_timebridge_mlp_residual_L64/20261127_112119_040680"
NAMES=("TimeBridge","TimeBridge-MLP","TimeBridge-WaveletMLP")
COLORS=("#75808B","#D19737","#247CB4")
LOG=logging.getLogger("wavelet_mlp")


class WaveletResidualMLP(nn.Module):
    """A_J temporal means + D1..D_J RMS and signed last values.

    Reconstructed historical bands are NOT future residual labels. A_J retains
    eight ordered bins, while detail RMS prevents oscillation cancellation.
    All 11 channels are decomposed within the available history.
    Additional features increase capacity relative to the plain MLP control.
    """
    def __init__(self,history,channels,horizon,hidden=32,dropout=.1):
        super().__init__()
        if history not in (32,64):raise ValueError("Expected L32 or L64")
        self.history,self.channels,self.horizon=history,channels,horizon
        self.levels=2 if history==32 else 3
        self.net=nn.Sequential(nn.Linear((10+2*self.levels)*channels+horizon,hidden),nn.GELU(),
            nn.Dropout(dropout),nn.Linear(hidden,horizon))
        nn.init.zeros_(self.net[-1].weight);nn.init.zeros_(self.net[-1].bias)

    def features(self,x,base):
        low,_,details=db3_multilevel(x,self.levels)
        low_centered=low-low[:,-1:]
        trend=low_centered.reshape(len(x),8,self.history//8,self.channels).mean(2).flatten(1)
        rms=torch.cat([d.square().mean(1).add(1e-12).sqrt() for d in details],dim=-1)
        signed_last=torch.cat([d[:,-1] for d in details],dim=-1)
        last=x[:,-1]
        return torch.cat((trend,rms,signed_last,last,x.std(1,unbiased=False),base-last[:,-1:]),dim=-1)

    def forward(self,x,base):
        return self.net(self.features(x,base))


def audit_predictions(table,frame,horizon,start):
    if len(table)!=len(frame)-start:raise ValueError("Test length mismatch")
    np.testing.assert_array_equal(table.cycle,frame.cycle.iloc[start:])
    np.testing.assert_allclose(table.SOH_true,frame.SOH.iloc[start:],atol=1e-10,rtol=0)
    np.testing.assert_array_equal(table.forecast_origin_row,
        np.repeat(np.arange(start,len(frame),horizon),horizon)[:len(table)])
    if not np.isfinite(table.SOH_pred).all():raise ValueError("Nonfinite predictions")


def export_bands(values,frame,start,horizon,processor,folder,device,history):
    levels=2 if history==32 else 3
    rows=[];max_error=0.
    with torch.no_grad():
        for o in range(start,len(frame),horizon):
            x=torch.from_numpy(values[o-history:o].copy())[None].to(device)
            low,detail,bands=db3_multilevel(x,levels)
            error=float((low+detail-x).abs().max().cpu());max_error=max(max_error,error)
            if error>1e-5:raise ValueError("History band sum mismatch")
            all_bands=[v[0,:,-1].cpu().numpy() for v in (low,*bands)]
            for t in range(history):
                rows.append({"forecast_origin_row":o,"historical_row":o-history+t,
                    "historical_cycle":int(frame.cycle.iloc[o-history+t]),
                    "SOH_observed":float(x[0,t,-1].cpu()*processor.std[-1]+processor.mean[-1]),
                    f"SOH_A{levels}":float(all_bands[0][t]*processor.std[-1]+processor.mean[-1]),
                    **{f"SOH_D{j}":float(all_bands[j][t]*processor.std[-1]) for j in range(1,levels+1)}})
    pd.DataFrame(rows).to_csv(folder/"historical_wavelet_bands.csv",index=False,encoding="utf-8-sig")
    return max_error


def write_summary(rows,output,history,levels):
    table=pd.DataFrame(rows)
    horizon_labels="/".join(str(h) for h in sorted(table.horizon.unique()))
    lines=["# TimeBridge + wavelet-input residual MLP","",
        f"CS2_37 L{history}, H={horizon_labels}; db3 level{levels}, symmetric window-local extension; seed2026; no new DBO.",
        "Same 50/10/10/10/20 protocol and frozen base as the preceding plain MLP run.",
        "Wavelet is supplied only to the residual MLP. Future residual targets are not decomposed.","",
        "| H | Model | MAE | RMSE | MAPE | R2 | Best epoch |",
        "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['horizon']} | {r['model']} | {r['MAE']:.6f} | {r['RMSE']:.6f} | {r['MAPE']:.6f} | {r['R2']:.6f} | {int(r['best_epoch'])} |")
    for h,g in table.groupby("horizon"):
        ix=g.set_index("model")
        if NAMES[2] not in ix.index:continue
        for control in NAMES[:2]:
            reduction=100*(1-ix.loc[NAMES[2],"MAE"]/ix.loc[control,"MAE"])
            lines.append(f"\nH={h}: wavelet MLP MAE reduction vs {control}: {reduction:.2f}%.")
    lines.extend(["","Epoch zero means validation selected the zero-correction fallback, not an effective learned correction.",
        f"Wavelet MLP has {2*levels*11*32} more parameters than plain MLP; this is not a capacity-matched pure wavelet ablation.",
        "MAPE ratio. Measured test labels only; interpolation is for plots only.",
        "One battery/seed, repeatedly inspected test split: exploratory results; test is never used for epoch selection."])
    (output/"summary.md").write_text("\n".join(lines),encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference",type=Path,default=REFERENCE)
    parser.add_argument("--output-root",type=Path,default=None)
    parser.add_argument("--horizons",type=int,nargs="+",choices=(4,8,12,16),default=[4,8,12])
    parser.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    cli=parser.parse_args()
    if len(set(cli.horizons))!=len(cli.horizons):parser.error("Duplicate horizons")
    if cli.device=="cuda" and not torch.cuda.is_available():parser.error("CUDA unavailable")
    device=torch.device("cuda" if cli.device=="auto" and torch.cuda.is_available() else "cpu" if cli.device=="auto" else cli.device)
    cfg=json.loads((cli.reference/"run_config.json").read_text(encoding="utf-8"))
    missing=set(cli.horizons)-set(cfg["horizons"])
    if missing:parser.error(f"Reference lacks requested horizons: {sorted(missing)}; run the plain MLP stage first")
    if cfg["bounds"]!=[502,603,703,804] or cfg["split"]!=[.5,.1,.1,.1,.2]:
        raise ValueError("Expected the audited CS2_37 residual split")
    if not json.loads((cli.reference/"artifact_verification.json").read_text())["passed"]:
        raise ValueError("Reference audit missing or unsuccessful")
    params=cfg["parameters"]
    history=params["seq_len"]
    if history not in (32,64):raise ValueError("Expected L32 or L64")
    levels=2 if history==32 else 3
    args=SimpleNamespace(**{**cfg["arguments"],**params,"device":str(device)})
    bounds=cfg["bounds"];frame=pd.read_csv(cli.reference/"health_factors.csv")
    m=load("wavelet_mlp_base",cli.reference/"timebridge_backbone.py")
    plain=load("wavelet_mlp_plain_reference",cli.reference/"residual_training.py")
    plotter=load("wavelet_mlp_plotter",cli.reference/"run_cs2_wavelet_timebridge.py")
    plotter.MODELS=NAMES;plotter.COLORS=COLORS
    processor=m.TrainOnlyPreprocessor();values=processor.fit_transform(frame,bounds[0])
    output_root=cli.output_root or ROOT/f"results/CS2_37_timebridge_wavelet_mlp_residual_L{history}"
    output=output_root/datetime.now().strftime("%Y%m%d_%H%M%S_%f");output.mkdir(parents=True)
    logging.basicConfig(level=logging.INFO,format="%(asctime)s | %(message)s",
        handlers=[logging.StreamHandler(),logging.FileHandler(output/"run.log",encoding="utf-8")])
    torch.set_num_threads(2)
    dump(output/"run_config.json",{**cfg,"reference":str(cli.reference),"horizons":cli.horizons,"models":NAMES,
        "wavelet":{"family":"db3","levels":levels,"boundary":"symmetric","input":f"each observed L{history} window only"},
        "wavelet_MLP":{"hidden":32,"dropout":.1,"input_dimension":f"{10+2*levels}*channels+H",
            "features":[f"A{levels} eight ordered means centered at last A{levels}",f"D1-D{levels} RMS",f"D1-D{levels} signed last values",
                "raw last values","raw standard deviations","base forecast minus last SOH"]},
        "base_trainings":0,"new_corrector_trainings":len(cli.horizons),"extra_parameters_vs_plain":2*levels*11*32})
    dump(output/"decomposition_verification.json",verify_decomposition(history,levels))
    frame.to_csv(output/"health_factors.csv",index=False,encoding="utf-8-sig")
    for path in (Path(__file__),ROOT/"src/residual_training.py",ROOT/"src/split_protocol.py",
                 cli.reference/"timebridge_backbone.py",cli.reference/"run_cs2_wavelet_timebridge.py"):
        shutil.copy2(path,output/path.name)
    rows=[];status={};checks=[]
    LOG.info("Output: %s",output)
    try:
        for h in cli.horizons:
            folder=output/f"horizon_{h:02d}";folder.mkdir()
            old=cli.reference/f"horizon_{h:02d}"
            status[f"H{h}"]="auditing_reference";dump(output/"run_status.json",status)
            bckpt=torch.load(old/NAMES[0]/"best_model.pt",map_location="cpu",weights_only=True)
            if bckpt["train_end"]!=bounds[0] or bckpt["validation_end"]!=bounds[1] or bckpt["parameters"]!=params:
                raise ValueError("Reference model protocol differs")
            for key in ("fill","mean","std"):
                np.testing.assert_allclose(bckpt["preprocessing"][key],processor.state()[key],atol=1e-10,rtol=0)
            base=m.build_plain_timebridge(SimpleNamespace(**bckpt["model_config"]))
            base.load_state_dict(bckpt["model_state_dict"]);base.to(device).eval()
            for p in base.parameters():p.requires_grad_(False)
            base_before=digest(base)
            rawckpt=torch.load(old/NAMES[1]/"best_corrector.pt",map_location="cpu",weights_only=True)
            if rawckpt["history"]!=history:raise ValueError("Reference MLP history differs")
            raw=plain.ResidualMLP(history,values.shape[1],h,rawckpt["hidden"],rawckpt["dropout"])
            raw.load_state_dict(rawckpt["model_state_dict"]);raw.to(device).eval()
            replay,_=plain.evaluate(base,raw,values,frame,h,bounds[-1],processor,device)
            tables={}
            for name in NAMES[:2]:
                saved=pd.read_csv(old/name/"test_predictions.csv");audit_predictions(saved,frame,h,bounds[-1])
                np.testing.assert_allclose(replay[name].SOH_pred,saved.SOH_pred,atol=1e-6,rtol=0)
                shutil.copytree(old/name,folder/name)
                dump(folder/name/"source.json",{"reference":str(old/name),"checkpoint_reproduced":True})
                info=json.loads((old/name/"metrics.json").read_text(encoding="utf-8"))
                info["source"]="audited_reference";rows.append(info);tables[name]=saved
            del raw
            dest=folder/NAMES[2];dest.mkdir()
            status[f"H{h}"]="training_wavelet_MLP";dump(output/"run_status.json",status)
            LOG.info("Training db3-input residual MLP H=%d",h)
            wavelet,info=train_corrector(base,values,args,h,bounds,dest,device,model_factory=WaveletResidualMLP)
            ckpt=torch.load(dest/"best_corrector.pt",map_location="cpu",weights_only=True)
            ckpt.update({"corrector_type":"WaveletResidualMLP","wavelet":"db3","levels":levels,"boundary":"symmetric"})
            torch.save(ckpt,dest/"best_corrector.pt")
            # Replay from SAVED best weights, never the final training epoch.
            wavelet.load_state_dict(ckpt["model_state_dict"]);wavelet.eval();wavelet_before=digest(wavelet)
            predictions,comp=evaluate(base,wavelet,values,frame,h,bounds[-1],processor,device)
            corrected=predictions[NAMES[1]];tables[NAMES[2]]=corrected
            audit_predictions(corrected,frame,h,bounds[-1])
            np.testing.assert_allclose(predictions[NAMES[0]].SOH_pred,tables[NAMES[0]].SOH_pred,atol=1e-6,rtol=0)
            comp.to_csv(dest/"forecast_components.csv",index=False,encoding="utf-8-sig")
            corrected.to_csv(dest/"test_predictions.csv",index=False,encoding="utf-8-sig")
            band_error=export_bands(values,frame,bounds[-1],h,processor,dest,device,history)
            if digest(base)!=base_before or digest(wavelet)!=wavelet_before:raise ValueError("Frozen parameters changed")
            row={"horizon":h,"model":NAMES[2],"source":"new_training","test_points":len(corrected),
                **m.metrics(corrected.SOH_true,corrected.SOH_pred),**info}
            rows.append(row);dump(dest/"metrics.json",row)
            pd.DataFrame([{"horizon_step":int(step),"points":len(g),**m.metrics(g.SOH_true,g.SOH_pred)}
                for step,g in corrected.groupby("horizon_step")]).to_csv(dest/"metrics_by_lead.csv",index=False)
            check={"horizon":h,"reference_checkpoints_reproduced":True,"base_frozen":True,
                "base_hash":base_before,"wavelet_MLP_hash":wavelet_before,"no_test_weight_updates":True,
                "historical_bands_max_scaled_error":band_error}
            checks.append(check);dump(folder/"frozen_verification.json",check)
            pd.DataFrame(rows).to_csv(output/"comparison.csv",index=False,encoding="utf-8-sig")
            plotter.plots(frame,rows,tables,output,h)
            performance_plot(rows,output,NAMES,COLORS);write_summary(rows,output,history,levels)
            LOG.info("H=%d WaveletMLP MAE=%.6f RMSE=%.6f MAPE=%.6f best=%d",h,row["MAE"],row["RMSE"],row["MAPE"],row["best_epoch"])
            status[f"H{h}"]="complete";dump(output/"run_status.json",status)
            del base,wavelet;gc.collect()
            if torch.cuda.is_available():torch.cuda.empty_cache()
        dump(output/"completion.json",{"complete":True,"base_trainings":0,"new_corrector_trainings":len(cli.horizons),"verification":checks})
    except Exception as exc:
        status["error"]=str(exc);dump(output/"run_status.json",status);LOG.exception("Wavelet MLP failed");raise
    LOG.info("Completed: %s",output);print(output,flush=True)


if __name__=="__main__":main()
