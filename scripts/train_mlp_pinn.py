"""Independent step-budgeted Phase B runner. Smoke mode never saves a model."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
import yaml

from src.mlp_pinn import (INPUT_FEATURES, PHYSICS_VERSION, data_loss,
                          physics_components, reconstruct)
from src.mlp_pinn_data import PointDataset, concatenate, to_device
from src.ml_models import build_model
from src.unet_pinn_ab import (configure_determinism, state_dict_sha256,
    dataset_artifact_sha256, validate_finite_gradients, cuda_peak_memory,
    environment_metadata, write_json)

ROOT = Path(__file__).resolve().parents[1]


def load_settings(path=ROOT / "configs/ml_models_config.yaml"):
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))["phase_b"]
    tc = cfg["training"]
    if (tc["optimizer"] != "adam" or tc["sampling_strategy"] != "uniform_valid_without_replacement"
            or cfg["target_representation"] != "nondimensional_perturbation"
            or cfg["selection_metric"] != "supervised_validation_loss"):
        raise ValueError("Unsupported Phase B experiment settings")
    for key in ("cases_per_batch", "supervised_points_per_case", "physics_points_per_case",
                "validation_points_per_case", "validation_physics_points_per_case",
                "validation_interval", "steps_per_epoch", "max_steps"):
        if int(tc[key]) != tc[key] or tc[key] < 1:
            raise ValueError(f"Positive integer required: {key}")
    if tc["learning_rate"] <= 0 or tc["weight_decay"] < 0:
        raise ValueError("Invalid Adam parameters")
    if any(not np.isfinite(v) or v < 0 for p in cfg["profiles"].values() for v in p.values()):
        raise ValueError("Invalid physics coefficients")
    return cfg


def training_indices(dataset, step, tc):
    """Each epoch is one shuffled traversal, including the final partial batch."""
    train = dataset.partitions["train"]
    size = tc["cases_per_batch"]
    batches = (len(train) + size - 1) // size
    epoch, offset = divmod(step, batches)
    rng = np.random.default_rng(np.random.SeedSequence([tc["sampling_seed"], epoch]))
    return rng.permutation(train)[offset * size:(offset + 1) * size].tolist()


def sample_batch(dataset, partition, indices, step, tc, digest=None):
    streams = {}
    for stream, key in (("supervised", "supervised_points_per_case"),
                        ("physics", "physics_points_per_case")):
        batches = []
        for index in indices:
            batch, ids = dataset.sample(partition, index, tc[key], tc["sampling_seed"], step, stream)
            batches.append(batch)
            if digest is not None:
                digest.update(f"{partition}:{step}:{dataset.case_ids[index]}:{stream}:".encode())
                digest.update(ids.astype("<i8").tobytes())
        streams[stream] = concatenate(batches)
    return streams


def validate(model, dataset, device, tc):
    """Fixed validation samples; case means, equal counts, no test access."""
    vt = dict(tc, supervised_points_per_case=tc["validation_points_per_case"],
              physics_points_per_case=tc["validation_physics_points_per_case"])
    rows, absolute, squared, count = [], np.zeros(3), np.zeros(3), 0
    digest = hashlib.sha256()
    model.eval()
    for index in dataset.partitions["validation"]:
        streams = sample_batch(dataset, "validation", [index], 0, vt, digest)
        sb, pb = [to_device(streams[k], device) for k in ("supervised", "physics")]
        with torch.no_grad():
            pred = model(sb["xy"], sb["conditions"])
            loss = data_loss(pred, sb)
            delta = (reconstruct(pred, sb["conditions"]) -
                     reconstruct(sb["target"], sb["conditions"])).cpu().numpy()
        with torch.enable_grad():
            parts = physics_components(model, pb)
        rows.append({"supervised_loss": float(loss), **{k: float(v.detach()) for k, v in parts.items()}})
        absolute += np.abs(delta).sum(0)
        squared += np.square(delta).sum(0)
        count += len(delta)
    result = {key: float(np.mean([r[key] for r in rows])) for key in rows[0]}
    result.update(physical_MAE=(absolute / count).tolist(), physical_RMSE=np.sqrt(squared / count).tolist(),
                  validation_sample_hash=digest.hexdigest(), valid_supervised_points=count,
                  valid_physics_points=len(rows) * vt["physics_points_per_case"])
    result.update({f"{k}_rms": result[k] ** .5 for k in parts})
    result["momentum_rms"] = (result["momentum_x"] + result["momentum_y"]) ** .5
    if not all(np.isfinite(result[k]) for k in rows[0]) or not np.isfinite(absolute).all() or not np.isfinite(squared).all():
        raise RuntimeError("Nonfinite validation metrics")
    model.train()
    return result


def run(args):
    cfg = load_settings(args.config)
    tc = cfg["training"]
    if args.steps < 1 or args.steps > tc["max_steps"]:
        raise ValueError("Explicit steps must be within configured budget")
    if args.smoke and args.steps > 3 or args.pilot and args.steps > 20:
        raise ValueError("Smoke is limited to 3 steps; pilot to 20 steps")
    if args.smoke and args.pilot:
        raise ValueError("Choose smoke or pilot")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    default = (ROOT / "outputs/diagnostics/mlp_pinn_preflight" if args.smoke else
               ROOT / "data/models" / args.profile / ("pilot" if args.pilot else "training"))
    output = Path(args.output) if args.output else default
    # Restrict destinations to the new family, including explicit overrides.
    resolved = output.resolve()
    allowed = [ROOT / "outputs/diagnostics", ROOT / "data/models" / args.profile]
    if not any(resolved.is_relative_to(p.resolve()) for p in allowed):
        raise ValueError("Output must be an isolated Phase B model or diagnostic directory")
    if output.exists():
        raise FileExistsError(f"Refusing to reuse output directory: {output}")
    dataset = PointDataset(ROOT / "data/pinn_dataset", ROOT / "data/models/unet_pinn/fixed_test_split.json", cfg["p_inf"])
    steps_per_epoch = (len(dataset.partitions["train"]) + tc["cases_per_batch"] - 1) // tc["cases_per_batch"]
    if tc["steps_per_epoch"] != steps_per_epoch:
        raise ValueError("steps_per_epoch must equal ceil(training cases / cases per batch)")
    configure_determinism(tc["seed"])
    model = build_model("mlp_pinn", **cfg["model"])
    initial_hash = state_dict_sha256(model.state_dict())
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=tc["learning_rate"], weight_decay=tc["weight_decay"])
    dataset_hash = dataset_artifact_sha256(dataset.files, dataset.root)
    metadata = {"model_name": "mlp_pinn", "model_config": cfg["model"],
        "training_config": tc, "steps": args.steps, "profile": args.profile,
        "loss_weights": cfg["profiles"][args.profile], "initial_state_hash": initial_hash,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "dataset_fingerprint": dataset_hash, **dataset.fingerprints(),
        "split_membership": {k: [dataset.case_ids[i] for i in v] for k, v in dataset.partitions.items()},
        "input_features": INPUT_FEATURES, "target_representation": cfg["target_representation"],
        "p_inf": cfg["p_inf"], "physics_operator": PHYSICS_VERSION,
        "selection_metric": cfg["selection_metric"], "smoke": args.smoke, "pilot": args.pilot,
        "environment": environment_metadata(device)}
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "resolved_config.json", cfg)
    weights = metadata["loss_weights"]
    history, best, best_state, best_step = [], float("inf"), None, None
    sample_digest = hashlib.sha256()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    def stamp():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return time.perf_counter()

    started = stamp()
    for step in range(args.steps):
        # Smoke uses a few actual train cases; regular runs traverse all 356.
        indices = (dataset.partitions["train"][:tc["cases_per_batch"]] if args.smoke
                   else training_indices(dataset, step, tc))
        streams = sample_batch(dataset, "train", indices, step, tc, sample_digest)
        sb, pb = [to_device(streams[k], device) for k in ("supervised", "physics")]
        optimizer.zero_grad(set_to_none=True)
        t0 = stamp()
        sup = data_loss(model(sb["xy"], sb["conditions"]), sb)
        t1 = stamp()
        compute = args.smoke or any(weights.values())
        parts = physics_components(model, pb) if compute else {}
        total = sup
        if compute:
            total = total + weights["continuity_weight"] * parts["continuity"] + weights["momentum_weight"] * (parts["momentum_x"] + parts["momentum_y"])
        t2 = stamp()
        if not torch.isfinite(total):
            raise RuntimeError("Nonfinite objective")
        total.backward()
        checked = validate_finite_gradients(model)
        norm = sum(float(p.grad.detach().square().sum()) for p in model.parameters() if p.grad is not None) ** .5
        if checked == 0 or not np.isfinite(norm) or norm == 0:
            raise RuntimeError("Missing, nonfinite or zero model gradients")
        t3 = stamp()
        optimizer.step()
        row = {"step": step + 1, "supervised_loss": float(sup.detach()),
            "total_loss": float(total.detach()), "physics_computed": compute,
            **{k: float(v.detach()) for k, v in parts.items()},
            "gradient_norm": norm, "finite_gradient_tensors": checked,
            "forward_seconds": t1-t0, "physics_seconds": t2-t1, "backward_seconds": t3-t2,
            "supervised_points": len(sb["xy"]), "collocation_points": len(pb["xy"]),
            "case_ids": [dataset.case_ids[i] for i in indices],
            "sample_sequence_hash": sample_digest.hexdigest()}
        if compute:
            row.update(weighted_continuity=weights["continuity_weight"] * row["continuity"],
                weighted_momentum=weights["momentum_weight"] * (row["momentum_x"]+row["momentum_y"]))
            row.update({f"{k}_rms": row[k] ** .5 for k in parts})
        if not args.smoke and ((step+1) % tc["validation_interval"] == 0 or step+1 == args.steps):
            metrics = validate(model, dataset, device, tc)
            row["validation"] = metrics
            if metrics["supervised_loss"] < best:
                best, best_step = metrics["supervised_loss"], step+1
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        history.append(row)
        print(json.dumps(row), flush=True)
    metadata.update(duration_seconds=stamp()-started, **cuda_peak_memory(device),
                    sample_sequence_hash=sample_digest.hexdigest(), best_step=best_step,
                    best_validation_loss=best if best_state is not None else None)
    after = dataset_artifact_sha256(dataset.files, dataset.root)
    if after != dataset_hash:
        raise RuntimeError("Dataset bytes changed during run")
    metadata["dataset_unchanged"] = True
    write_json(output / "experiment_metadata.json", metadata)
    write_json(output / "training_history.json", {"steps": history})
    if not args.smoke:
        torch.save({"model_state_dict": best_state, "metadata": metadata}, output / "coordinate_mlp.pt")
    print(json.dumps({"output": str(output), **{k:v for k,v in metadata.items() if k != "split_membership"}}, indent=2), flush=True)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=["mlp_pinn_supervised", "mlp_pinn_physics"], required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/ml_models_config.yaml")
    parser.add_argument("--output", type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
