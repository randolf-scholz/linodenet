import io
from collections.abc import Callable
from copy import deepcopy

import pytest
import torch
from torch import Tensor, nn
from torch.func import functional_call, grad, vmap
from torch.nn.functional import mse_loss
from torch.nn.utils import parametrize as torch_reference
from torch.optim import SGD
from torch.optim.swa_utils import AveragedModel

from torch_parametrize import (
    ParametrizationList,
    cached,
    evaluate_parametrizations,
    is_parametrized,
    register_forward_pre_hook,
    register_parametrization,
    update_parametrizations,
)


class UpperTriangular(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.triu()

    def right_inverse(self, y: Tensor) -> Tensor:
        return y


class ScaleByTwo(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return 2 * x

    def right_inverse(self, y: Tensor) -> Tensor:
        return y / 2


class ShiftByOne(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return x + 1

    def right_inverse(self, y: Tensor) -> Tensor:
        return y - 1


def is_upper_triangular(x: Tensor) -> bool:
    return torch.equal(x, x.triu())


def assert_update_refreshes_parametrized_weight(model: nn.Module) -> None:
    model.train()
    inputs = torch.randn(3, 5)
    target = torch.randn(3, 4)
    optimizer = SGD(model.parameters(), lr=0.1)

    update_parametrizations(model)
    assert isinstance(model.weight, Tensor)
    weight_before = model.weight.detach().clone()
    outputs_before = model(inputs).detach().clone()
    params_before = [parameter.detach().clone() for parameter in model.parameters()]

    model.zero_grad(set_to_none=True)
    loss = mse_loss(model(inputs), target)
    loss.backward()
    optimizer.step()

    weight_after_step = model.weight.detach().clone()
    assert weight_after_step.equal(weight_before) or weight_after_step.isnan().all()

    update_parametrizations(model)

    assert is_upper_triangular(model.weight)
    assert not torch.equal(model.weight, weight_before)
    assert not torch.allclose(model(inputs), outputs_before)
    assert any(
        not torch.equal(parameter.detach(), before)
        for parameter, before in zip(model.parameters(), params_before, strict=True)
    )


def test_register_parametrization_and_is_parametrized() -> None:
    model = nn.Linear(in_features=5, out_features=4, bias=False)

    assert not is_parametrized(model)
    assert not is_parametrized(model, "weight")
    assert not is_upper_triangular(model.weight)

    result = register_parametrization(model, "weight", UpperTriangular())

    assert result is model
    assert is_parametrized(model)
    assert is_parametrized(model, "weight")
    assert not is_parametrized(model, "bias")
    assert is_upper_triangular(model.weight)


def test_cached_refreshes_parametrizations_on_exit() -> None:
    model = nn.Linear(in_features=5, out_features=4, bias=False)
    register_parametrization(model, "weight", UpperTriangular())

    optimizer = SGD(model.parameters(), lr=0.1)
    inputs = torch.randn(3, 5)
    target = torch.randn(3, 4)

    update_parametrizations(model)
    weight_before = model.weight.detach().clone()

    with cached(model):
        model.zero_grad(set_to_none=True)
        loss = mse_loss(model(inputs), target)
        loss.backward()
        optimizer.step()

        weight_during_context = model.weight.detach().clone()
        assert weight_during_context.isnan().all()

    assert is_upper_triangular(model.weight)
    assert not torch.equal(model.weight, weight_before)
    assert not torch.equal(model.weight, weight_during_context)


def test_parametrized_model_training_requires_explicit_refresh() -> None:
    model = nn.Linear(in_features=5, out_features=4, bias=False)
    register_parametrization(model, "weight", UpperTriangular())

    assert is_upper_triangular(model.weight)
    assert_update_refreshes_parametrized_weight(model)


def test_update_parametrizations_heals_connections_after_to() -> None:
    model = nn.Linear(in_features=5, out_features=4, bias=False)
    register_parametrization(model, "weight", UpperTriangular())

    assert isinstance(model.parametrizations, nn.ModuleDict)
    parametrization = model.parametrizations["weight"]
    assert isinstance(parametrization, nn.Module)
    assert isinstance(model.weight, Tensor)
    assert model.weight is parametrization.cached_parameter

    model = model.to(dtype=torch.float64)
    assert isinstance(model.parametrizations, nn.ModuleDict)
    parametrization = model.parametrizations["weight"]
    assert isinstance(parametrization, nn.Module)
    assert isinstance(model.weight, Tensor)
    assert model.weight is not parametrization.cached_parameter

    update_parametrizations(model)

    assert model.weight is parametrization.cached_parameter
    assert model.weight.dtype == torch.float64
    assert is_upper_triangular(model.weight)


def test_register_parametrization_new_installs_parametrization_list() -> None:
    model = nn.Linear(in_features=4, out_features=4, bias=False)

    register_parametrization(model, "weight", ScaleByTwo())
    assert is_parametrized(model, "weight")

    parametrization = model.parametrizations["weight"]
    assert isinstance(parametrization, ParametrizationList)
    assert len(parametrization) == 1
    assert torch.allclose(model.weight, 2 * parametrization.original)


def test_register_parametrization_new_appends_on_second_registration() -> None:
    model = nn.Linear(in_features=4, out_features=4, bias=False)

    register_parametrization(model, "weight", ScaleByTwo())
    register_parametrization(model, "weight", ShiftByOne())
    assert is_parametrized(model, "weight")
    parametrization = model.parametrizations["weight"]
    assert isinstance(parametrization, ParametrizationList)
    assert len(parametrization) == 2
    assert is_parametrized(model, "weight")
    assert torch.allclose(model.weight, 2 * parametrization.original + 1)


class Exp(nn.Module):
    r"""Saves its output for the backward pass, so a freed graph cannot be reused."""

    def forward(self, x: Tensor) -> Tensor:
        return x.exp()


def make_exp_model() -> nn.Linear:
    torch.manual_seed(0)
    return register_parametrization(nn.Linear(5, 4), "weight", Exp())


def get_weight_parametrization(model: nn.Module) -> ParametrizationList:
    assert isinstance(model.parametrizations, nn.ModuleDict)
    parametrization = model.parametrizations["weight"]
    assert isinstance(parametrization, ParametrizationList)
    return parametrization


def pickle_roundtrip(model: nn.Module) -> nn.Module:
    buffer = io.BytesIO()
    torch.save(model, buffer)
    buffer.seek(0)
    return torch.load(buffer, weights_only=False)


@pytest.mark.parametrize(
    "copy",
    [
        deepcopy,
        lambda model: deepcopy(deepcopy(model)),
        lambda model: deepcopy(model.to(torch.float64)).to(torch.float32),
        lambda model: AveragedModel(model).module,
        pickle_roundtrip,
    ],
    ids=["deepcopy", "deepcopy-twice", "deepcopy-after-to", "averaged", "pickle"],
)
def test_copies_are_independent_and_trainable(
    copy: Callable[[nn.Module], nn.Module],
) -> None:
    layer = make_exp_model()
    expected = layer.weight.detach().clone()
    model = copy(nn.Sequential(layer)).get_submodule("0")
    update_parametrizations(model)
    parametrization = get_weight_parametrization(model)

    assert isinstance(model.weight, Tensor)
    assert model.weight is parametrization.cached_parameter
    assert torch.allclose(model.weight, expected)

    model(torch.randn(3, 5)).sum().backward()
    assert parametrization.is_stale
    assert parametrization.original.grad is not None
    assert get_weight_parametrization(layer).original.grad is None
    assert layer.weight.isfinite().all()


@pytest.mark.parametrize("copy", [deepcopy, pickle_roundtrip])
def test_copies_are_ready_without_refresh(
    copy: Callable[[nn.Module], nn.Module],
) -> None:
    source = make_exp_model()
    model = copy(source)
    parametrization = get_weight_parametrization(model)

    assert isinstance(model.weight, Tensor)
    assert model.weight is parametrization.cached_parameter
    assert torch.equal(model.weight, source.weight)
    model(torch.randn(3, 5)).sum().backward()
    assert parametrization.original.grad is not None


def test_frozen_parameter() -> None:
    model = nn.Linear(5, 4).requires_grad_(False)
    expected = model.weight.exp()
    register_parametrization(model, "weight", Exp())
    update_parametrizations(model)

    assert torch.equal(model.weight, expected)
    assert not model.weight.requires_grad


def test_refresh_without_grad_keeps_original_trainable() -> None:
    model = make_exp_model()
    with torch.no_grad():
        update_parametrizations(model)

    model(torch.randn(3, 5)).sum().backward()
    assert get_weight_parametrization(model).original.grad is not None


@pytest.mark.parametrize("assign", [False, True])
def test_state_dict_roundtrip(assign: bool) -> None:
    source, model = make_exp_model(), make_exp_model()
    with torch.no_grad():
        get_weight_parametrization(source).original.add_(1)
    update_parametrizations(source)

    state_dict = source.state_dict()
    assert set(state_dict) == {"bias", "parametrizations.weight.original"}

    model.load_state_dict(state_dict, assign=assign)
    parametrization = get_weight_parametrization(model)
    assert torch.equal(model.weight, source.weight)

    model(torch.randn(3, 5)).sum().backward()
    assert parametrization.original.grad is not None
    assert parametrization.is_stale


def test_load_state_dict_after_to() -> None:
    source, model = make_exp_model(), make_exp_model().to(torch.float64)
    with torch.no_grad():
        get_weight_parametrization(source).original.add_(1)
    update_parametrizations(source)

    model.load_state_dict(source.state_dict())
    parametrization = get_weight_parametrization(model)
    assert model.weight is parametrization.cached_parameter
    assert torch.allclose(model.weight, source.weight.double())

    model(torch.randn(3, 5, dtype=torch.float64)).sum().backward()
    assert parametrization.original.grad is not None


@pytest.mark.parametrize("compiled", [False, True], ids=["eager", "compiled"])
@pytest.mark.parametrize(
    "scenario", ["accumulation", "skipped-step", "no-grad", "inference-mode"]
)
def test_forward_hook_matches_torch(scenario: str, compiled: bool) -> None:
    def train(register: Callable[..., nn.Module], *, hook: bool) -> list[float]:
        torch.manual_seed(0)
        layer = nn.Linear(5, 4)
        register(layer, "weight", Exp())
        model = torch.compile(layer) if compiled else layer
        assert isinstance(model, nn.Module)
        if hook:
            register_forward_pre_hook(model)

        optimizer = SGD(layer.parameters(), lr=0.01)
        scaler = torch.amp.GradScaler("cpu", init_scale=1024.0)
        inputs = torch.randn(3, 5)
        losses: list[float] = []
        for step in range(6):
            if scenario == "no-grad":
                with torch.no_grad():
                    model(inputs)
            if scenario == "inference-mode":
                with torch.inference_mode():
                    model(inputs)
            if scenario != "accumulation" or step % 2 == 0:
                optimizer.zero_grad()
            loss = model(inputs).square().mean()
            losses.append(loss.item())
            if scenario == "skipped-step" and step == 1:
                loss = loss * torch.inf
            scaler.scale(loss).backward()
            if scenario != "accumulation" or step % 2 == 1:
                scaler.step(optimizer)
                scaler.update()
        return losses

    expected = train(torch_reference.register_parametrization, hook=False)
    actual = train(register_parametrization, hook=True)
    assert actual == pytest.approx(expected)
    assert actual[-1] < actual[0]


@pytest.mark.parametrize("tensor_name", ["weight", "bias"])
def test_mixing_with_torch_parametrizations_raises(tensor_name: str) -> None:
    model = nn.Linear(5, 4)
    torch_reference.register_parametrization(model, "weight", Exp())

    with pytest.raises(NotImplementedError, match="Mixing both APIs"):
        register_parametrization(model, tensor_name, Exp())


class Affine(nn.Module):
    r"""Transformation with a parameter and a buffer of its own."""

    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(2.0))
        self.register_buffer("shift", torch.tensor(0.5))

    def forward(self, x: Tensor) -> Tensor:
        return self.scale * x + self.shift


def make_mixed_model(register: Callable[..., nn.Module]) -> nn.Module:
    r"""Combine unparametrized, partially and fully parametrized layers."""
    torch.manual_seed(0)
    first, last = nn.Linear(5, 4), nn.Linear(4, 2)
    register(first, "weight", Affine())
    register(first, "weight", Exp())
    register(last, "weight", Affine())
    register(last, "bias", Exp())
    return nn.Sequential(first, nn.Linear(4, 4), nn.BatchNorm1d(4), last).eval()


@pytest.mark.parametrize(
    "select",
    [
        lambda _: True,
        lambda key: key.endswith("original"),
        lambda key: key.endswith("scale"),
        lambda key: "parametrizations" not in key,
    ],
    ids=["all", "originals", "transformation-parameters", "unparametrized"],
)
def test_evaluate_parametrizations_matches_torch(select: Callable[[str], bool]) -> None:
    model = make_mixed_model(register_parametrization)
    reference = make_mixed_model(torch_reference.register_parametrization)
    before = {key: tensor.clone() for key, tensor in model.state_dict().items()}
    inputs = torch.randn(3, 5)
    params = {
        key: param.detach() + 0.1
        for key, param in model.named_parameters()
        if select(key)
    }
    assert params

    def loss(params: dict[str, Tensor], x: Tensor) -> Tensor:
        tensors = evaluate_parametrizations(model, params)
        return functional_call(model, tensors, (x,)).square().sum()

    def expected_loss(params: dict[str, Tensor], x: Tensor) -> Tensor:
        return functional_call(reference, params, (x,)).square().sum()

    torch.testing.assert_close(loss(params, inputs), expected_loss(params, inputs))
    actual = grad(loss)(params, inputs)
    torch.testing.assert_close(actual, grad(expected_loss)(params, inputs))
    assert all(gradient.any() for gradient in actual.values())

    # per-sample gradients
    samples = inputs.unsqueeze(1)
    torch.testing.assert_close(
        vmap(grad(loss), (None, 0))(params, samples),
        vmap(grad(expected_loss), (None, 0))(params, samples),
    )
    torch.testing.assert_close(dict(model.state_dict()), before, rtol=0, atol=0)


def test_evaluate_parametrizations_keeps_other_entries() -> None:
    model = make_mixed_model(register_parametrization)
    state_dict = model.state_dict()
    keys = set(state_dict)
    result = evaluate_parametrizations(model, state_dict)

    replaced = {
        "0.parametrizations.weight.original": "0.weight",
        "3.parametrizations.weight.original": "3.weight",
        "3.parametrizations.bias.original": "3.bias",
    }
    assert set(state_dict) == keys  # the input is not modified
    assert set(result) == keys - set(replaced) | set(replaced.values())
    assert all(result[key] is state_dict[key] for key in keys - set(replaced))
    for name in replaced.values():
        assert torch.equal(result[name], model.get_buffer(name))


def test_forward_hook_requires_parametrization() -> None:
    with pytest.raises(ValueError, match="no ParametrizationList"):
        register_forward_pre_hook(nn.Linear(5, 4))
