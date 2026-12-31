"""Evaluate a verified coordinate A/B pair, with explicit validation/test choice."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from src.ml_models import build_model
from src.mlp_pinn_data import PointDataset
from src.mlp_pinn_evaluation import validate_pair, evaluate_case
from src.unet_pinn_ab import dataset_artifact_sha256, write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--supervised",type=Path,required=True,help="A coordinate_mlp.pt")
    parser.add_argument("--physics",type=Path,required=True,help="B coordinate_mlp.pt")
    parser.add_argument("--partition",choices=["validation","test"],required=True)
    parser.add_argument("--case-count",type=int,default=0,help="0 evaluates entire chosen partition")
    parser.add_argument("--point-batch",type=int,default=512)
    parser.add_argument("--physics-points",type=int,default=2048,help="0 evaluates all valid collocation points")
    parser.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.point_batch<1 or min(args.physics_points,args.case_count)<0:
        raise ValueError("Invalid evaluation budget")
    if not args.output.resolve().is_relative_to(Path("outputs").resolve()):
        raise ValueError("Evaluation destination must be under outputs")
    if args.output.exists():
        raise FileExistsError("Refusing to overwrite evaluation")
    checkpoints={name:torch.load(path,map_location="cpu",weights_only=False)
                 for name,path in (("supervised",args.supervised),("physics",args.physics))}
    metadata={name:c["metadata"] for name,c in checkpoints.items()}
    validate_pair(metadata["supervised"],metadata["physics"])
    dataset=PointDataset(p_inf=metadata["supervised"]["p_inf"])
    fingerprint=dataset_artifact_sha256(dataset.files,dataset.root)
    if fingerprint!=metadata["supervised"]["dataset_fingerprint"]:
        raise ValueError("Dataset bytes do not match checkpoint provenance")
    if dataset.fingerprints()!={k:metadata["supervised"][k] for k in dataset.fingerprints()}:
        raise ValueError("Split provenance mismatch")
    device=torch.device(args.device)
    models={}
    for name,checkpoint in checkpoints.items():
        model=build_model("mlp_pinn",**metadata[name]["model_config"])
        model.load_state_dict(checkpoint["model_state_dict"],strict=True)
        if not all(torch.isfinite(p).all() for p in model.parameters()):
            raise ValueError("Nonfinite checkpoint")
        models[name]=model.to(device).eval()
    indices=dataset.partitions[args.partition]
    if args.case_count:
        indices=indices[:args.case_count]
    args.output.mkdir(parents=True,exist_ok=False)
    metric_rows = []
    for index in indices:
        result=evaluate_case(dataset,index,models,device,args.point_batch,args.physics_points)
        write_json(args.output/f"{dataset.case_ids[index]}.json",result)
        for row in result["metrics"]:
            for channel,variable in enumerate(("p","Ux","Uy")):
                metric_rows.append(dict(case_id=result["case_id"],model=row["model"],region=row["region"],
                    variable=variable,count=row["count"],MAE=row["MAE"][channel],RMSE=row["RMSE"][channel]))
        print(result["case_id"],flush=True)
    with (args.output/"field_metrics.csv").open("w",newline="",encoding="utf-8") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(metric_rows[0]))
        writer.writeheader()
        writer.writerows(metric_rows)
    pooled=[]
    for region,variable in sorted({(r["region"],r["variable"]) for r in metric_rows}):
        row=dict(region=region,variable=variable)
        for model in models:
            selected=[r for r in metric_rows if (r["region"],r["variable"],r["model"])==(region,variable,model)]
            count=sum(r["count"] for r in selected)
            row[f"{model}_MAE"]=sum(r["MAE"]*r["count"] for r in selected)/count
            row[f"{model}_RMSE"]=float(np.sqrt(sum(r["RMSE"]**2*r["count"] for r in selected)/count))
        for metric in ("MAE","RMSE"):
            row[f"B_minus_A_{metric}"]=row[f"physics_{metric}"]-row[f"supervised_{metric}"]
        pooled.append(row)
    write_json(args.output/"pooled_field_metrics.json",{"regions":pooled})
    write_json(args.output/"evaluation.json",{
        "controlled_comparison":True,"partition":args.partition,"case_count":len(indices),
        "dataset_fingerprint":fingerprint,"checkpoints":{k:str(v) for k,v in
            (("supervised",args.supervised),("physics",args.physics))},
        "channel_order":["p [m2/s2]","Ux [m/s]","Uy [m/s]"],
        "warning":"Lower residuals do not establish better CFD field accuracy. Cp is a binned near-surface proxy; CFD residual uses centered grid differences, models use autograd.",
        "metadata":metadata})


if __name__=="__main__":
    main()
