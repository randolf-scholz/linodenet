from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import torch
from torch import Tensor, nn
from torch._dynamo import OptimizedModule
from torch.nn.functional import mse_loss
from torch.optim import SGD

from torch_parametrize import register_parametrization, update_parametrizations


class UpperTriangular(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.triu()

    def right_inverse(self, y: Tensor) -> Tensor:
        return y


class UpperTriangularWithoutInverse(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return x.triu()


def is_upper_triangular(x: Tensor) -> bool:
    return torch.equal(x, x.triu())


def make_parametrized_model() -> nn.Linear:
    model = nn.Linear(in_features=5, out_features=4, bias=False)
    register_parametrization(model, "weight", UpperTriangular())
    return model


def assert_update_refreshes_parametrized_weight(model: nn.Module) -> None:
    # model.train()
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


def test_register_parametrization_uses_upper_triangular_cache() -> None:
    model = nn.Linear(in_features=5, out_features=4, bias=False)

    assert not is_upper_triangular(model.weight)
    register_parametrization(model, "weight", UpperTriangular())
    assert is_upper_triangular(model.weight)


class TestTorchScript:
    def test_training_freshly_scripted_model(self) -> None:
        jit = getattr(torch, "jit", None)
        script = getattr(jit, "script", None)
        if not callable(script):
            pytest.skip("torch.jit.script is unavailable in this PyTorch build")

        model = make_parametrized_model()
        scripted = script(model)

        assert is_upper_triangular(scripted.weight)
        assert_update_refreshes_parametrized_weight(scripted)

    def test_training_scripted_model_without_right_inverse(self) -> None:
        jit = getattr(torch, "jit", None)
        script = getattr(jit, "script", None)
        if not callable(script):
            pytest.skip("torch.jit.script is unavailable in this PyTorch build")

        # The chain mixes modules with and without a right inverse.
        model = make_parametrized_model()
        register_parametrization(model, "weight", UpperTriangularWithoutInverse())
        scripted = script(model)

        assert_update_refreshes_parametrized_weight(scripted)

    def test_scripted_refresh_without_grad_keeps_original_trainable(self) -> None:
        jit = getattr(torch, "jit", None)
        script = getattr(jit, "script", None)
        if not callable(script):
            pytest.skip("torch.jit.script is unavailable in this PyTorch build")

        scripted = script(make_parametrized_model())
        with torch.no_grad():
            update_parametrizations(scripted)
        scripted(torch.randn(3, 5)).sum().backward()

        assert scripted.parametrizations.weight.original.grad is not None

    def test_training_deserialized_scripted_model(self) -> None:
        jit = getattr(torch, "jit", None)
        script = getattr(jit, "script", None)
        save = getattr(jit, "save", None)
        load = getattr(jit, "load", None)
        if not (callable(script) and callable(save) and callable(load)):
            pytest.skip("requires torch.jit.script, torch.jit.save, and torch.jit.load")

        model = make_parametrized_model()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            save(script(model), path)
            scripted = load(path)

        assert is_upper_triangular(scripted.weight)
        assert_update_refreshes_parametrized_weight(scripted)


class TestTorchCompile:
    def test_training_freshly_compiled_model(self) -> None:
        model = make_parametrized_model()
        compiled = torch.compile(model)

        assert isinstance(compiled, OptimizedModule)
        assert is_upper_triangular(compiled.weight)
        assert_update_refreshes_parametrized_weight(compiled)


class TestTorchExport:
    @staticmethod
    def export_module(module: nn.Module) -> nn.Module:
        inputs = torch.randn(3, 5)
        return torch.export.export(module, args=(inputs,)).module()

    @staticmethod
    def deserialize_module(module: nn.Module) -> nn.Module:
        exported_program = torch.export.export(module, args=(torch.randn(3, 5),))

        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt2"
            torch.export.save(exported_program, path)
            return torch.export.load(path).module()

    @pytest.mark.xfail(
        raises=NotImplementedError,
        reason="torch.export does not support exporting entrypoints (https://github.com/pytorch/pytorch/issues/167631)",
        strict=True,
    )
    def test_training_freshly_exported_model(self) -> None:
        model = make_parametrized_model()
        exported = self.export_module(model)

        assert isinstance(exported.weight, Tensor)
        assert is_upper_triangular(exported.weight)
        assert_update_refreshes_parametrized_weight(exported)

    @pytest.mark.xfail(
        raises=NotImplementedError,
        reason="torch.export does not support exporting entrypoints (https://github.com/pytorch/pytorch/issues/167631)",
        strict=True,
    )
    def test_training_deserialized_exported_model(self) -> None:
        model = make_parametrized_model()
        exported = self.deserialize_module(model)

        assert isinstance(exported.weight, Tensor)
        assert is_upper_triangular(exported.weight)
        assert_update_refreshes_parametrized_weight(exported)
