"""Immutable CFD point sampling. No generated dataset or spatial split."""
from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import binary_erosion

from src.ml_data_split import build_holdout_fold, load_or_create_fixed_test_split
from src.ml_supervised import near_wall_region_mask, wake_region_mask, physical_to_targets
from src.unet_pinn_ab import membership_sha256


def reference_nut_gradient(nut, xy, valid):
    """Second-order centered physical gradients; require a valid 3x3 stencil."""
    x, y = xy[0, :, 0].astype(np.float64), xy[:, 0, 1].astype(np.float64)
    if (np.any(np.diff(x) <= 0) or np.any(np.diff(y) <= 0)
            or not np.allclose(xy[..., 0], x[None, :])
            or not np.allclose(xy[..., 1], y[:, None])):
        raise ValueError("Expected increasing Cartesian coordinates")
    gy, gx = np.gradient(nut.astype(np.float64), y, x, edge_order=2)
    gradient = np.stack((gx, gy), -1)
    support = binary_erosion(valid & np.isfinite(nut) & (nut >= 0), np.ones((3, 3)))
    return gradient.astype(np.float32), support & np.isfinite(gradient).all(-1)


class PointDataset:
    def __init__(self, root=Path("data/pinn_dataset"),
                 split_path=Path("data/models/unet_pinn/fixed_test_split.json"), p_inf=0.):
        self.root, self.p_inf = Path(root), float(p_inf)
        self.files = sorted((self.root / "cases").glob("*/*.npz"))
        self.metadata = []
        for path in self.files:
            with np.load(path, allow_pickle=False) as z:
                self.metadata.append(json.loads(z["metadata"].item()))
        self.case_ids = [m["case_id"] for m in self.metadata]
        if not Path(split_path).is_file():
            raise FileNotFoundError("Existing split required; never create or regenerate it")
        split = load_or_create_fixed_test_split(self.case_ids, Path(split_path))
        fold = build_holdout_fold(split.development_indices, self.case_ids, .2, 42)
        self.partitions = {"train": fold.train_indices, "validation": fold.val_indices,
                           "test": split.test_indices}
        if tuple(map(len, [self.case_ids, *self.partitions.values()])) != (558, 356, 90, 112):
            raise RuntimeError("Expected immutable 558/356/90/112 case population")
        sets = [set(v) for v in self.partitions.values()]
        if any(a & b for i, a in enumerate(sets) for b in sets[i+1:]):
            raise RuntimeError("Overlapping case partitions")

    def fingerprints(self):
        return {f"{name}_fingerprint": membership_sha256([self.case_ids[i] for i in ids])
                for name, ids in self.partitions.items()}

    @lru_cache(maxsize=4)
    def case(self, index):
        with np.load(self.files[index], allow_pickle=False) as z:
            a = {k: z[k].copy() for k in z.files if k != "metadata"}
        m = self.metadata[index]
        conditions = np.array([m["camber_percent"] / 100,
            m["camber_position_tenths"] / 10 if m["camber_percent"] else 0.,
            m["thickness_percent"] / 100, m["aoa_deg"], m["U_inf"], m["chord"],
            self.p_inf, m["nu"]], np.float32)
        if not np.isfinite(conditions).all() or min(conditions[4:6]) <= 0 or conditions[7] <= 0:
            raise ValueError("Invalid physical case metadata")
        if (len(m["naca_code"]) != 4 or not 0 <= conditions[0] < .1
                or not 0 < conditions[2] < 1
                or (conditions[0] > 0 and not 0 < conditions[1] < 1)):
            raise ValueError("Expected meaningful four-digit NACA geometry parameters")
        physical = np.stack((a["p"], a["U"][..., 0], a["U"][..., 1]), -1)
        valid = ((a["fluid_mask"] > .5) & (a["interpolation_valid_mask"] > .5)
                 & np.isfinite(physical).all(-1) & np.isfinite(a["xy"]).all(-1))
        gradient, support = reference_nut_gradient(a["nut"], a["xy"], valid)
        physics = valid & support & (a["physics_valid_mask"] > .5)
        wall = near_wall_region_mask(a["xy"], a["fluid_mask"], m["chord"], .05)
        wake = wake_region_mask(a["xy"], a["fluid_mask"], m["chord"], m["aoa_deg"], .9, 1.75, .2)
        a.update(conditions=conditions, valid=valid, physics=physics, nut_gradient=gradient,
                 weight=(1 + 3 * wall + 3 * wake).astype(np.float32), wall=wall, wake=wake,
                 physical=physical, target=physical_to_targets(a["p"], a["U"][..., 0],
                     a["U"][..., 1], m["U_inf"], "nondimensional_perturbation", self.p_inf).transpose(1, 2, 0))
        return a

    def points(self, index, ids):
        a = self.case(index)
        ids = np.asarray(ids, dtype=np.int64)
        result = {k: torch.from_numpy(np.ascontiguousarray(a[k].reshape(-1, a[k].shape[-1])[ids]
                    if a[k].ndim == 3 else a[k].ravel()[ids])).float()
                  for k in ("xy", "target", "weight", "nut", "nut_gradient")}
        result["conditions"] = torch.from_numpy(np.tile(a["conditions"], (len(ids), 1)))
        return result

    def sample(self, partition, index, count, seed, step, stream):
        if index not in self.partitions[partition]:
            raise ValueError("Case is outside requested partition")
        if count < 1 or stream not in ("supervised", "physics"):
            raise ValueError("Positive count and known sampling stream required")
        a = self.case(index)
        eligible = np.flatnonzero(a["physics" if stream == "physics" else "valid"])
        if not len(eligible):
            raise RuntimeError("Empty valid point support")
        if count > len(eligible):
            raise ValueError("Point count exceeds valid support for sampling without replacement")
        token = f"{seed}:{step}:{self.case_ids[index]}:{stream}".encode()
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(token).digest()[:8], "little"))
        ids = rng.choice(eligible, count, replace=False)
        return self.points(index, ids), ids


def to_device(batch, device):
    return {k: v.to(device) for k, v in batch.items()}


def concatenate(batches):
    return {k: torch.cat([b[k] for b in batches]) for k in batches[0]}
