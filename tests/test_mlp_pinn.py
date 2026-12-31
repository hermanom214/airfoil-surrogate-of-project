"""Independent analytical verification for the coordinate model family."""
import hashlib
from pathlib import Path

import numpy as np
import pytest
import torch

from src.ml_models import build_model
from src.mlp_pinn import (coordinate_gradient, rans_residuals, reconstruct,
                          physics_components, predict_batched)
from src.mlp_pinn_data import PointDataset, reference_nut_gradient
from src.unet_pinn_ab import configure_determinism, state_dict_sha256
from scripts.train_mlp_pinn import load_settings, sample_batch, training_indices


def coordinates():
    return torch.tensor([[.2, -.3], [.7, .6], [1.3, -.8]], dtype=torch.float64, requires_grad=True)


@pytest.mark.parametrize("chord", [.4, 2.7])
@pytest.mark.parametrize("speed", [7., 23.])
def test_derivatives_and_chain_rule(chord, speed, record_property):
    xy = coordinates()
    x, y = (xy / chord).unbind(1)
    c = xy.new_tensor([.02, .4, .12, 3., speed, chord, 17., .01]).repeat(len(xy), 1)
    targets = torch.stack((3*x+4*y, x*x+y*y, x*y), 1)
    physical = reconstruct(targets, c)
    expected = [xy.new_tensor([1.5*speed**2/chord, 2*speed**2/chord]).repeat(len(xy), 1),
        torch.stack((2*speed*x/chord, 2*speed*y/chord), 1),
        torch.stack((speed*y/chord, speed*x/chord), 1)]
    for channel, (field, reference) in enumerate(zip(physical.unbind(1), expected)):
        record_property(f"channel_{channel}_max_derivative_error", float((coordinate_gradient(field,xy)-reference).abs().max().detach()))
        torch.testing.assert_close(coordinate_gradient(field, xy), reference, atol=1e-11, rtol=1e-12)
    torch.testing.assert_close(physical[:, 0], 17 + .5*speed**2*(3*x+4*y))
    torch.testing.assert_close(physical[:, 1], speed*(1+x*x+y*y))
    torch.testing.assert_close(physical[:, 2], speed*x*y)


@pytest.mark.parametrize("b,c", [(0., 0.), (.3, -.2)])
def test_polynomial_conservative_variable_viscosity(b, c, record_property):
    xy = coordinates()
    x, y = xy.unbind(1)
    nu = .07
    nut = (.4 + b*x + c*y).detach()
    physical = torch.stack((3*x+4*y+11, x*x+y*y, x*y), 1)
    grad = xy.new_tensor([b, c]).repeat(len(xy), 1)
    rc, rx, ry = rans_residuals(physical, xy, nut, grad, nu)
    effective = .47+b*x+c*y
    # Hand-derived: Rc=3x, Axx=2x, Ayy=0, Axy=3y.
    expected_x = 5*x**3+7*x*y*y+3 - (5*effective+2*b*x+3*c*y)
    expected_y = 5*x*x*y+y**3+4-3*b*y
    for name, actual, expected in zip(("continuity","momentum_x","momentum_y"),(rc, rx, ry), (3*x, expected_x, expected_y)):
        record_property(f"{name}_max_error",float((actual-expected).abs().max().detach()))
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)


def test_divergence_free_and_constant_fields():
    xy = coordinates()
    x, y = xy.unbind(1)
    zeros = torch.zeros(len(xy), dtype=xy.dtype)
    physical = torch.stack((-2*(x*x+y*y)+19, 2*x, -2*y), 1)
    rc, rx, ry = rans_residuals(physical, xy, zeros, torch.zeros_like(xy), .3)
    for residual in (rc, rx, ry):
        torch.testing.assert_close(residual, zeros, atol=1e-12, rtol=0)
    rc, rx, ry = rans_residuals(torch.ones_like(physical), xy, zeros, torch.zeros_like(xy), .3)
    for residual in (rc, rx, ry):
        torch.testing.assert_close(residual, zeros, atol=0, rtol=0)


@pytest.mark.parametrize("n", [1, 7, 65])
def test_model_shape_batched_inference_and_initialization(n):
    configure_determinism(42)
    model = build_model("mlp_pinn")
    h = state_dict_sha256(model.state_dict())
    configure_determinism(42)
    assert state_dict_sha256(build_model("mlp_pinn").state_dict()) == h
    xy = torch.rand(n, 2)
    conditions = torch.tensor([.02, .4, .12, 4., 20., 2., 13., 1.5e-5]).repeat(n, 1)
    assert model(xy, conditions).shape == (n, 3)
    torch.testing.assert_close(predict_batched(model, xy, conditions, 3),
                               reconstruct(model(xy, conditions), conditions))


def test_physics_parameter_gradients():
    configure_determinism(42)
    model = build_model("mlp_pinn", hidden_width=16, hidden_layers=3).double()
    xy = coordinates().detach()
    batch = {"xy": xy, "conditions": xy.new_tensor([.02,.4,.12,4.,7.,2.7,13.,.03]).repeat(3,1),
             "nut": xy.new_full((3,), .02), "nut_gradient": xy.new_full((3,2), .01)}
    parts = physics_components(model, batch)
    (parts["continuity"] + parts["momentum_x"] + parts["momentum_y"]).backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert all(torch.isfinite(g).all() for g in grads)
    assert sum(g.square().sum().item() for g in grads) > 0
    # Physics is invariant to a uniform pressure offset (output pressure bias).
    assert model.net[-1].bias.grad[0].item() == 0


def test_actual_model_normalization_against_analytic_tanh():
    model = build_model("mlp_pinn",hidden_width=1,hidden_layers=1).double()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.net[0].weight[0,:2] = torch.tensor([.7,-1.3])
        model.net[-1].weight[:,0] = torch.tensor([1.,2.,3.])
    xy = coordinates()
    chord,speed=2.7,7.
    c=xy.new_tensor([0.,0.,.12,4.,speed,chord,17.,.01]).repeat(len(xy),1)
    physical=reconstruct(model(xy,c),c)
    # Account for float32 assignment values when constructing float64 reference.
    a,b=model.net[0].weight[0,:2].detach()
    z=(a*xy[:,0]+b*xy[:,1])/chord
    first=(1-z.tanh().square())[:,None]*xy.new_tensor([a,b])[None]/chord
    second=-2*z.tanh()[:,None]*(1-z.tanh().square())[:,None]*xy.new_tensor([a*a,a*b])[None]/chord**2
    for channel,scale in enumerate((.5*speed**2,2*speed,3*speed)):
        gradient=coordinate_gradient(physical[:,channel],xy)
        torch.testing.assert_close(gradient,scale*first,atol=1e-12,rtol=1e-12)
        torch.testing.assert_close(coordinate_gradient(gradient[:,0],xy),scale*second,atol=1e-12,rtol=1e-12)


def test_reference_gradient_physical_units_and_mask():
    x, y = np.linspace(-2, 3, 21), np.linspace(-1, 2, 17)
    xx, yy = np.meshgrid(x, y)
    xy = np.stack((xx, yy), -1)
    nut = 3 + .2*xx**2 + .3*yy**2
    valid = np.ones(xx.shape, bool)
    valid[8, 9] = False
    gradient, support = reference_nut_gradient(nut, xy, valid)
    assert not support[7:10, 8:11].any()
    assert not support[0].any() and not support[:, -1].any()
    np.testing.assert_allclose(gradient[support], np.stack((.4*xx, .6*yy), -1)[support], atol=1e-7)


@pytest.fixture(scope="module")
def dataset():
    if not Path("data/pinn_dataset/cases").exists():
        pytest.skip("Immutable local CFD data unavailable")
    return PointDataset()


def test_real_split_and_sampling(dataset):
    assert list(map(len, dataset.partitions.values())) == [356,90,112]
    for partition, indices in dataset.partitions.items():
        index = indices[0]
        for stream in ("supervised", "physics"):
            batch, ids = dataset.sample(partition, index, 64, 42, 0, stream)
            again, ids2 = dataset.sample(partition, index, 64, 42, 0, stream)
            assert np.array_equal(ids, ids2)
            a = dataset.case(index)
            assert a["fluid_mask"].ravel()[ids].all()
            assert a["interpolation_valid_mask"].ravel()[ids].all()
            if stream == "physics":
                assert a["physics_valid_mask"].ravel()[ids].all()
                assert a["physics"].ravel()[ids].all()
            assert all(torch.equal(v, again[k]) for k,v in batch.items())
            assert torch.isfinite(batch["target"]).all()
    with pytest.raises(ValueError, match="partition"):
        dataset.sample("train", dataset.partitions["test"][0], 4, 42, 0, "physics")


def test_paired_sequences_and_epoch_coverage(dataset):
    tc = load_settings()["training"]
    indices = training_indices(dataset, 0, tc)
    a, b = hashlib.sha256(), hashlib.sha256()
    left = sample_batch(dataset, "train", indices, 0, tc, a)
    right = sample_batch(dataset, "train", indices, 0, tc, b)
    assert a.hexdigest() == b.hexdigest()
    for stream in left:
        assert all(torch.equal(v, right[stream][k]) for k,v in left[stream].items())
    coverage = [i for step in range(178) for i in training_indices(dataset, step, tc)]
    assert sorted(coverage) == sorted(dataset.partitions["train"])
    assert set(training_indices(dataset,178,tc)) <= set(dataset.partitions["train"])


def test_physics_rejects_implicit_viscosity_gradient():
    xy = coordinates()
    with pytest.raises(ValueError, match="detached"):
        rans_residuals(torch.ones(3,3), xy, xy[:,0], torch.zeros_like(xy), .1)


def test_pair_comparison_rejects_different_samples():
    from src.mlp_pinn_evaluation import validate_pair
    cfg = load_settings()
    common = dict(model_name="mlp_pinn", model_config=cfg["model"], training_config=cfg["training"],
        steps=10, initial_state_hash="a", dataset_fingerprint="d", train_fingerprint="t",
        validation_fingerprint="v", test_fingerprint="f", split_membership={}, input_features=[],
        target_representation=cfg["target_representation"], p_inf=0., physics_operator="test",
        selection_metric=cfg["selection_metric"], pilot=True, sample_sequence_hash="same", smoke=False)
    a = dict(common,profile="mlp_pinn_supervised",loss_weights=cfg["profiles"]["mlp_pinn_supervised"])
    b = dict(common,profile="mlp_pinn_physics",loss_weights=cfg["profiles"]["mlp_pinn_physics"])
    validate_pair(a,b)
    b["sample_sequence_hash"]="different"
    with pytest.raises(ValueError,match="sample_sequence_hash"):
        validate_pair(a,b)


def test_field_evaluator_and_curves(dataset):
    from src.mlp_pinn_evaluation import evaluate_case
    model = build_model("mlp_pinn", hidden_width=8, hidden_layers=2)
    model.eval()
    result = evaluate_case(dataset,dataset.partitions["validation"][0],
                           {"supervised":model,"physics":model},torch.device("cpu"),4096,16)
    assert len(result["metrics"]) == 8
    for row in result["metrics"]:
        assert np.isfinite(row["RMSE"]).all()
    residuals = result["residual_RMS_Rc_Rmx_Rmy"]
    assert residuals["supervised"] == residuals["physics"]
    assert all(np.isfinite(v).all() for v in residuals.values())
    assert result["profiles"]["Cp_proxy_upper"]
    assert result["profiles"]["wake_deficit_xc_1.4"]


def test_fixed_validation_samples(dataset):
    from scripts.train_mlp_pinn import validate
    # Restrict this mechanical test to two validation cases, never train or test.
    import copy
    small = copy.copy(dataset)
    small.partitions = dict(dataset.partitions,validation=dataset.partitions["validation"][:2])
    tc = dict(load_settings()["training"],validation_points_per_case=16,validation_physics_points_per_case=8)
    model = build_model("mlp_pinn",hidden_width=8,hidden_layers=2)
    a = validate(model,small,torch.device("cpu"),tc)
    b = validate(model,small,torch.device("cpu"),tc)
    assert a == b
    assert a["valid_supervised_points"] == 32
    assert a["valid_physics_points"] == 16


def test_runner_budget_and_collision_guards():
    import argparse
    from scripts.train_mlp_pinn import run
    args=argparse.Namespace(config=Path("configs/ml_models_config.yaml"),steps=4,smoke=True,
        pilot=False,device="cpu",profile="mlp_pinn_physics",output=Path("outputs/diagnostics"))
    with pytest.raises(ValueError,match="limited"):
        run(args)
    args.steps=1
    with pytest.raises(FileExistsError,match="reuse"):
        run(args)
