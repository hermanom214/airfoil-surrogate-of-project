"""Phase B pointwise surrogate and physical-coordinate continuum RANS operator."""
from __future__ import annotations

import torch
from torch import nn

PHYSICS_VERSION = "coordinate-autograd-conservative-dev3-variable-nut-v1"
INPUT_FEATURES = ["x/chord", "y/chord", "m/0.1", "p/0.5", "t/0.2",
                  "AoA_radians", "U_inf/20m_s"]


class CoordinateMLP(nn.Module):
    """Independent points; conditions are [m,p,t,AoA_deg,U_inf,chord,p_inf,nu].

    Normalization happens inside forward, so differentiation with respect to
    physical xy includes the chain rule. No batch coupling or stochastic layers.
    """
    def __init__(self, hidden_layers=5, hidden_width=128, activation="tanh"):
        super().__init__()
        if hidden_layers < 1 or hidden_width < 1 or activation != "tanh":
            raise ValueError("Positive depth/width and smooth tanh are required")
        dims = [7] + [hidden_width] * hidden_layers + [3]
        layers = []
        for i, (a, b) in enumerate(zip(dims[:-1], dims[1:])):
            layers.append(nn.Linear(a, b))
            if i < hidden_layers:
                layers.append(nn.Tanh())
        self.net = nn.Sequential(*layers)

    def forward(self, xy, conditions):
        if xy.ndim != 2 or xy.shape[1] != 2 or conditions.shape != (len(xy), 8):
            raise ValueError("Expected xy [N,2], conditions [N,8]")
        if torch.any(conditions[:, 4:6] <= 0):
            raise ValueError("U_inf and chord must be positive")
        features = torch.cat((xy / conditions[:, 5:6],
            conditions[:, :3] / conditions.new_tensor([.1, .5, .2]),
            conditions[:, 3:4] * (torch.pi / 180), conditions[:, 4:5] / 20), 1)
        return self.net(features)


def reconstruct(targets, conditions):
    """[p*, ux*, uy*] -> modified kinematic p, Ux, Uy in physical units."""
    us = conditions[:, 4]
    return torch.stack((conditions[:, 6] + .5 * us.square() * targets[:, 0],
                        us * (1 + targets[:, 1]), us * targets[:, 2]), 1)


def coordinate_gradient(field, xy):
    """Pointwise derivative, also valid for constant/linear manufactured fields."""
    if not field.requires_grad:
        return xy * 0
    result = torch.autograd.grad(field.sum(), xy, create_graph=True,
                                 retain_graph=True, allow_unused=True)[0]
    return xy * 0 if result is None else result + xy * 0


def rans_residuals(physical, xy, nut, nut_gradient, nu):
    """Dimensional Rc,Rmx,Rmy. nut_gradient is explicitly dnut/d(physical xy).

    Reference nut values are constants at collocation points, so differentiate
    strain and add the variable-viscosity product terms explicitly. Do not pass
    a differentiable nut here (which would double count those terms).
    """
    if nut.requires_grad or nut_gradient.requires_grad:
        raise ValueError("Reference nut and explicit gradients must be detached")
    if nut.shape != (len(xy),) or nut_gradient.shape != xy.shape:
        raise ValueError("Invalid reference viscosity shapes")
    p, u, v = physical.unbind(1)
    gp, gu, gv = [coordinate_gradient(f, xy) for f in (p, u, v)]
    ux, uy = gu.unbind(1)
    vx, vy = gv.unbind(1)
    rc = ux + vy
    axx, ayy, axy = 2 * (ux - rc / 3), 2 * (vy - rc / 3), uy + vx
    gxx, gyy, gxy = [coordinate_gradient(f, xy) for f in (axx, ayy, axy)]
    effective = nu + nut
    nx, ny = nut_gradient.unbind(1)
    stress_x = effective * (gxx[:, 0] + gxy[:, 1]) + nx * axx + ny * axy
    stress_y = effective * (gxy[:, 0] + gyy[:, 1]) + nx * axy + ny * ayy
    return (rc, u * ux + v * uy + u * rc + gp[:, 0] - stress_x,
            u * vx + v * vy + v * rc + gp[:, 1] - stress_y)


def physics_components(model, batch):
    xy = batch["xy"].detach().clone().requires_grad_(True)
    c = batch["conditions"]
    physical = reconstruct(model(xy, c), c)
    rc, rx, ry = rans_residuals(physical, xy, batch["nut"], batch["nut_gradient"], c[:, 7])
    scale_c = c[:, 5] / c[:, 4]
    scale_m = c[:, 5] / c[:, 4].square()
    return {"continuity": (rc * scale_c).square().mean(),
            "momentum_x": (rx * scale_m).square().mean(),
            "momentum_y": (ry * scale_m).square().mean(),
            "dimensional_continuity": rc.square().mean(),
            "dimensional_momentum_x": rx.square().mean(),
            "dimensional_momentum_y": ry.square().mean()}


def data_loss(prediction, batch):
    # Equal channels; weights 1/4/4/7, normalized by sampled weight sum.
    return ((prediction - batch["target"]).square().mean(1) * batch["weight"]).sum() / batch["weight"].sum()


def predict_batched(model, xy, conditions, batch_size=4096):
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    with torch.no_grad():
        return torch.cat([reconstruct(model(xy[i:i+batch_size], conditions[i:i+batch_size]),
                                      conditions[i:i+batch_size])
                          for i in range(0, len(xy), batch_size)])
