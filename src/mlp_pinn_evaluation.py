"""Evaluation after numerical verification; no training or test-based selection."""
from __future__ import annotations

import numpy as np
import torch

from src.mlp_pinn import physics_components, predict_batched
from src.mlp_pinn_data import to_device
from src.ml_supervised import body_coordinates
from src.unet_pinn import rans_residuals as grid_residuals
from src.unet_pinn_field_evaluation import region_masks


def validate_pair(a, b):
    if (a["profile"], b["profile"]) != ("mlp_pinn_supervised", "mlp_pinn_physics"):
        raise ValueError("Expected supervised A and physics B")
    if any(m["smoke"] for m in (a, b)):
        raise ValueError("Smoke diagnostics are not trained models")
    keys = ["model_name", "model_config", "training_config", "steps", "initial_state_hash",
            "dataset_fingerprint", "train_fingerprint", "validation_fingerprint", "test_fingerprint",
            "split_membership", "input_features", "target_representation", "p_inf", "physics_operator",
            "selection_metric", "pilot", "sample_sequence_hash"]
    problems = [k for k in keys if k not in a or k not in b or a[k] != b[k]]
    if problems:
        raise ValueError(f"Incompatible controlled pair: {problems}")
    if a["loss_weights"] != {"continuity_weight": 0., "momentum_weight": 0.}:
        raise ValueError("Supervised arm must have zero physics weights")
    if not any(b["loss_weights"].values()):
        raise ValueError("Physics arm must have nonzero regularization")


def binned_curve(position, values, mask, edges):
    result = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        selected = mask & (position >= lo) & (position < hi)
        if selected.any():
            result.append({"position": float((lo+hi)/2), "count": int(selected.sum()),
                           **{k: float(v[selected].mean()) for k,v in values.items()}})
    return result


def profiles(a, predictions, meta, p_inf):
    """Binned stored-point proxies, not wall extrapolation or true surface Cp."""
    xb, yb = body_coordinates(a["xy"], meta["chord"], meta["aoa_deg"])
    xb, yb = xb/meta["chord"], yb/meta["chord"]
    fields = {"CFD": a["physical"], **predictions}
    cp = {k: (v[...,0]-p_inf)/(.5*meta["U_inf"]**2) for k,v in fields.items()}
    near = a["valid"] & (a["airfoil_sdf"] > 0) & (a["airfoil_sdf"] <= .03*meta["chord"])
    # Classify by the NACA mean camber line, including symmetric profiles.
    m, p = meta["camber_percent"]/100, meta["camber_position_tenths"]/10
    camber = np.zeros_like(xb)
    if m:
        if not 0 < p < 1:
            raise ValueError("Invalid cambered NACA location")
        camber = np.where(xb<p, m/p**2*(2*p*xb-xb**2),
                          m/(1-p)**2*((1-2*p)+2*p*xb-xb**2))
    result = {"Cp_proxy_upper": binned_curve(xb,cp,near & (yb>=camber),np.linspace(0,1,51)),
              "Cp_proxy_lower": binned_curve(xb,cp,near & (yb<camber),np.linspace(0,1,51))}
    deficit = {k: 1-v[...,1]/meta["U_inf"] for k,v in fields.items()}
    dx = float(np.median(np.diff(a["xy"][0,:,0])))/meta["chord"]
    for station in (1.1, 1.4, 1.7):
        result[f"wake_deficit_xc_{station}"] = binned_curve(yb,deficit,
            a["valid"] & (np.abs(xb-station)<=1.5*dx), np.linspace(-.3,.3,61))
    return result


def evaluate_case(dataset, index, models, device, point_batch=512, physics_points=2048):
    a, meta = dataset.case(index), dataset.metadata[index]
    xy = torch.from_numpy(a["xy"].reshape(-1,2)).float().to(device)
    conditions = torch.from_numpy(np.tile(a["conditions"],(len(xy),1))).to(device)
    predictions = {name: predict_batched(model,xy,conditions,point_batch).cpu().numpy().reshape(a["physical"].shape)
                   for name,model in models.items()}
    metrics = []
    for region, mask in region_masks(a["xy"],a["valid"],meta["chord"],meta["aoa_deg"]).items():
        if not mask.any():
            continue
        for name, pred in predictions.items():
            error = pred[mask].astype(np.float64)-a["physical"][mask]
            metrics.append({"model":name,"region":region,"count":int(mask.sum()),
                "MAE": np.abs(error).mean(0).tolist(), "RMSE": np.sqrt(np.square(error).mean(0)).tolist()})
    eligible = np.flatnonzero(a["physics"])
    # physics_points=0 means every eligible point, in memory-bounded chunks.
    if physics_points > 0 and len(eligible)>physics_points:
        eligible = np.random.default_rng(42+index).choice(eligible,physics_points,replace=False)
    totals = {name: np.zeros(3) for name in models}
    for start in range(0,len(eligible),point_batch):
        ids = eligible[start:start+point_batch]
        pb = to_device(dataset.points(index,ids),device)
        for name,model in models.items():
            with torch.enable_grad():
                parts = physics_components(model,pb)
            totals[name] += np.array([float(parts[k].detach()) for k in ("continuity","momentum_x","momentum_y")])*len(ids)
    # CFD reference residual is a grid finite-difference continuum diagnostic.
    physical = torch.from_numpy(a["physical"].transpose(2,0,1)[None]).float()
    gridxy = torch.from_numpy(a["xy"][None]).float()
    nut = torch.from_numpy(a["nut"][None,None]).float()
    rc,rx,ry = grid_residuals(physical,gridxy,nut,torch.tensor([meta["nu"]]))
    scales = [meta["chord"]/meta["U_inf"],meta["chord"]/meta["U_inf"]**2,meta["chord"]/meta["U_inf"]**2]
    reference = [float(np.sqrt(np.mean((r.numpy().ravel()[eligible]*s)**2))) for r,s in zip((rc,rx,ry),scales)]
    residuals = {name: np.sqrt(total/len(eligible)).tolist() for name,total in totals.items()}
    residuals["CFD_grid_continuum"] = reference
    return {"case_id":meta["case_id"],"metrics":metrics,"residual_RMS_Rc_Rmx_Rmy":residuals,
            "physics_point_ids":eligible.tolist(),"profiles":profiles(a,predictions,meta,dataset.p_inf)}
