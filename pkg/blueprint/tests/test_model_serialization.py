r"""Demonstration of model configuration inference and export."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import Tensor, nn

from blueprint import infer_blueprint, validate_blueprint
from blueprint.serialization import deserialize_model, serialize_model


class TestSerialization:
    def test_linear(self) -> None:
        model = nn.Linear(4, 8, bias=False)
        spec = infer_blueprint(model)
        validate_blueprint(model, spec)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.zip"
            serialize_model(model, path)
            deserialized = deserialize_model(path)

        assert isinstance(deserialized, nn.Linear)
        assert deserialized.in_features == 4
        assert deserialized.out_features == 8
        assert deserialized.bias is None

    def test_sequential(self) -> None:
        model = nn.Sequential(
            nn.Linear(4, 8),
            nn.ReLU(),
        )
        spec = infer_blueprint(model)
        validate_blueprint(model, spec)

        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.zip"
            serialize_model(model, path)
            deserialized = deserialize_model(path)

        assert isinstance(deserialized, nn.Sequential)
        assert len(deserialized) == 2
        assert isinstance(deserialized[0], nn.Linear)
        assert deserialized[0].in_features == 4
        assert deserialized[0].out_features == 8
        assert isinstance(deserialized[1], nn.ReLU)
        assert isinstance(original_weight := model[0].weight, Tensor)
        assert isinstance(deserialized_weight := deserialized[0].weight, Tensor)
        assert torch.equal(original_weight, deserialized_weight)
