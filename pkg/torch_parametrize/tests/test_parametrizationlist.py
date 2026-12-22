import pytest
import torch
from torch import Tensor, nn
from torch.nn.functional import mse_loss
from torch.optim import SGD
from torch.testing import assert_close

from torch_parametrize import (
    ParametrizationList,
    get_parametrizations,
    update_parametrizations,
)


class SkewSymmetric(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return (x - x.mT) / 2

    def right_inverse(self, y: Tensor) -> Tensor:
        return y


class CayleyMap(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        eye = torch.eye(x.shape[-1], dtype=x.dtype, device=x.device)
        return torch.linalg.lstsq(eye + x, eye - x).solution

    def right_inverse(self, y: Tensor) -> Tensor:
        return self.forward(y)


class ReZero(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scalar = nn.Parameter(torch.tensor(0.0))

    def forward(self, x: Tensor) -> Tensor:
        return self.scalar * x

    def right_inverse(self, _: Tensor) -> None:
        return None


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


class SquareWithoutInverse(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.square()


def register_parametrization_list(
    module: nn.Module,
    tensor_name: str,
    *parametrizations: nn.Module,
) -> ParametrizationList:
    tensor = getattr(module, tensor_name)
    assert isinstance(tensor, nn.Parameter)

    wrapper = ParametrizationList([], original=tensor)
    for parametrization in parametrizations:
        wrapper.append(parametrization)

    match getattr(module, "parametrizations", None):
        case None:
            module.register_module(
                "parametrizations",
                nn.ModuleDict({tensor_name: wrapper}),
            )
        case nn.ModuleDict() as parametrization_dict:
            parametrization_dict[tensor_name] = wrapper
        case value:
            raise TypeError(f"Expected a nn.ModuleDict, but got {type(value)}!")

    match getattr(module, "parametrized_tensors", None):
        case None:
            module.register_module(
                "parametrized_tensors",
                nn.ParameterDict({tensor_name: wrapper.original}),
            )
        case nn.ParameterDict() as parametrized_tensors:
            parametrized_tensors[tensor_name] = wrapper.original
        case value:
            raise TypeError(f"Expected a nn.ParameterDict, but got {type(value)}!")

    delattr(module, tensor_name)
    module.register_buffer(tensor_name, wrapper.cached_parameter)
    update_parametrizations(module)
    return wrapper


def run_training_step(model: nn.Module, /) -> tuple[Tensor, Tensor]:
    inputs = torch.randn(8, 4)
    target = torch.randn(8, 4)
    optimizer = SGD(model.parameters(), lr=0.1)

    output_before = model(inputs).detach().clone()
    loss_before = mse_loss(output_before, target)

    model.zero_grad(set_to_none=True)
    loss = mse_loss(model(inputs), target)
    loss.backward()
    optimizer.step()
    update_parametrizations(model)

    output_after = model(inputs).detach().clone()
    loss_after = mse_loss(output_after, target)

    assert torch.isfinite(loss)
    assert torch.isfinite(loss_after)
    assert not torch.allclose(output_after, output_before)

    return loss_before, loss_after


def test_parametrization_list_skew_symmetric_then_cayley_supports_training_step() -> (
    None
):
    torch.manual_seed(0)
    model = nn.Linear(4, 4, bias=False)

    parametrization = register_parametrization_list(
        model,
        "weight",
        SkewSymmetric(),
        CayleyMap(),
    )

    parametrizations = get_parametrizations(model)
    assert parametrizations is not None
    assert parametrizations["weight"] is parametrization
    assert len(parametrization) == 2
    assert_close(model.weight @ model.weight.mT, torch.eye(4))

    weight_before = model.weight.detach().clone()
    run_training_step(model)

    assert_close(model.weight @ model.weight.mT, torch.eye(4))
    assert not torch.allclose(model.weight, weight_before)


def test_parametrization_list_skew_symmetric_cayley_and_rezero_supports_training_step() -> (
    None
):
    torch.manual_seed(0)
    model = nn.Linear(4, 4, bias=False)

    parametrization = register_parametrization_list(
        model,
        "weight",
        SkewSymmetric(),
        CayleyMap(),
        ReZero(),
    )

    parametrizations = get_parametrizations(model)
    assert parametrizations is not None
    assert parametrizations["weight"] is parametrization
    assert len(parametrization) == 3
    assert torch.allclose(model.weight, torch.zeros_like(model.weight))

    rezero = parametrization[-1]
    assert isinstance(rezero, ReZero)
    scalar_before = rezero.scalar.detach().clone()

    run_training_step(model)

    assert not torch.allclose(rezero.scalar, scalar_before)
    assert not torch.allclose(model.weight, torch.zeros_like(model.weight))


def test_parametrization_list_accepts_modules_in_constructor() -> None:
    tensor = nn.Parameter(torch.tensor([[1.0, -2.0], [0.5, 3.0]]))
    parametrization = ParametrizationList([ScaleByTwo(), ShiftByOne()], original=tensor)

    assert len(parametrization) == 2
    assert parametrization.original is tensor
    assert_close(parametrization.cached_parameter, 2 * tensor + 1)


def test_parametrization_list_right_inverse_inverts_forward_in_reverse_order() -> None:
    tensor = nn.Parameter(torch.zeros(2, 2))
    parametrization = ParametrizationList([], original=tensor)
    parametrization.append(ScaleByTwo())
    parametrization.append(ShiftByOne())

    original = torch.tensor([[1.0, -2.0], [0.5, 3.0]])
    transformed = parametrization(original)
    recovered = parametrization.right_inverse(transformed)

    assert recovered is not None
    assert torch.allclose(transformed, 2 * original + 1)
    assert torch.allclose(recovered, original)


@pytest.mark.parametrize(
    ("modules", "expected"),
    [
        ([SquareWithoutInverse()], 1),
        ([ScaleByTwo(), SquareWithoutInverse()], 1),
        ([ScaleByTwo(), ShiftByOne()], 2),
    ],
    ids=["no-inverse", "mixed", "all-inverses"],
)
def test_refresh_evaluates_twice_only_for_pullback(
    modules: list[nn.Module], expected: int
) -> None:
    original = nn.Parameter(torch.tensor([[1.0, -2.0], [0.5, 3.0]]))
    parametrization = ParametrizationList(modules, original=original)
    calls: list[int] = []
    handle = modules[0].register_forward_hook(lambda *_: calls.append(1))

    parametrization.update_parametrization()
    handle.remove()

    assert len(calls) == expected
    assert_close(parametrization.cached_parameter, parametrization(original))


def test_missing_right_inverse_leaves_class_and_original_unchanged() -> None:
    original = torch.tensor([[1.0, -2.0], [0.5, 3.0]])
    parametrization = ParametrizationList(
        [ScaleByTwo(), SquareWithoutInverse()],
        original=nn.Parameter(original.clone()),
    )
    parametrization.update_parametrization()

    assert not hasattr(SquareWithoutInverse, "right_inverse")
    assert parametrization.right_inverse(original) is None
    assert_close(parametrization.original.detach(), original)
    assert_close(parametrization.cached_parameter.detach(), (2 * original).square())
