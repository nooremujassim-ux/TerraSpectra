
import pytest
import torch

from src.models.hyperspectral_hybrid import HyperspectralHybridViT
from src.evaluation.hybrid_explainability import HybridGradCAM


@pytest.fixture
def model():
    return HyperspectralHybridViT()


@pytest.fixture
def sample():
    return torch.randn(1, 1, 200, 5, 5)


def test_gradcam_output_shape(model, sample):
    explainer = HybridGradCAM(model)

    try:
        heatmap = explainer.generate(sample)
        assert heatmap.shape == (1, 200, 5, 5)
    finally:
        explainer.close()


def test_gradcam_values_are_finite(model, sample):
    explainer = HybridGradCAM(model)

    try:
        heatmap = explainer.generate(sample)
        assert torch.isfinite(heatmap).all()
    finally:
        explainer.close()


def test_gradcam_values_are_normalized(model, sample):
    explainer = HybridGradCAM(model)

    try:
        heatmap = explainer.generate(sample)
        assert heatmap.min().item() >= 0.0
        assert heatmap.max().item() <= 1.0
    finally:
        explainer.close()


def test_gradcam_supports_explicit_target_class(model, sample):
    explainer = HybridGradCAM(model)

    try:
        heatmap = explainer.generate(sample, target_class=1)
        assert heatmap.shape == (1, 200, 5, 5)
    finally:
        explainer.close()


def test_gradcam_hooks_are_removed(model, sample):
    explainer = HybridGradCAM(model)

    forward_hooks_before = len(explainer.target_layer._forward_hooks)
    backward_hooks_before = len(explainer.target_layer._backward_hooks)

    explainer.close()

    assert len(explainer.target_layer._forward_hooks) == forward_hooks_before - 1
    assert len(explainer.target_layer._backward_hooks) == backward_hooks_before - 1
def test_gradcam_normalizes_each_batch_sample(model):
    sample = torch.randn(2, 1, 200, 5, 5)
    explainer = HybridGradCAM(model)

    try:
        heatmap = explainer.generate(sample)

        assert heatmap.shape == (2, 200, 5, 5)

        for sample_map in heatmap:
            assert sample_map.min().item() == pytest.approx(0.0, abs=1e-6)
            assert sample_map.max().item() == pytest.approx(1.0, abs=1e-6)
    finally:
        explainer.close()


def test_gradcam_targets_layer_before_spectral_pooling(model):
    explainer = HybridGradCAM(model)

    try:
        assert explainer.target_layer is model.cnn[-2]
        assert isinstance(model.cnn[-1], torch.nn.AdaptiveAvgPool3d)
    finally:
        explainer.close()
def test_gradcam_rejects_non_tensor_input(model):
    explainer = HybridGradCAM(model)

    try:
        with pytest.raises(TypeError, match="torch.Tensor"):
            explainer.generate([[1, 2, 3]])
    finally:
        explainer.close()


def test_gradcam_rejects_invalid_input_dimensions(model):
    explainer = HybridGradCAM(model)

    try:
        invalid_input = torch.randn(1, 200, 5, 5)

        with pytest.raises(ValueError, match="Expected input shape"):
            explainer.generate(invalid_input)
    finally:
        explainer.close()


def test_gradcam_rejects_empty_batch(model):
    explainer = HybridGradCAM(model)

    try:
        empty_input = torch.empty(0, 1, 200, 5, 5)

        with pytest.raises(ValueError, match="must not be empty"):
            explainer.generate(empty_input)
    finally:
        explainer.close()


def test_gradcam_rejects_incorrect_spectral_bands(model):
    explainer = HybridGradCAM(model)

    try:
        invalid_input = torch.randn(1, 1, 150, 5, 5)

        with pytest.raises(ValueError, match="Expected input dimensions"):
            explainer.generate(invalid_input)
    finally:
        explainer.close()


def test_gradcam_rejects_invalid_target_class(model, sample):
    explainer = HybridGradCAM(model)

    try:
        with pytest.raises(ValueError, match="between 0 and"):
            explainer.generate(sample, target_class=2)
    finally:
        explainer.close()


def test_gradcam_rejects_target_class_batch_mismatch(model):
    explainer = HybridGradCAM(model)

    try:
        sample_batch = torch.randn(2, 1, 200, 5, 5)
        target_classes = torch.tensor([0])

        with pytest.raises(ValueError, match="batch size"):
            explainer.generate(sample_batch, target_class=target_classes)
    finally:
        explainer.close()


def test_gradcam_rejects_non_integer_target_tensor(model, sample):
    explainer = HybridGradCAM(model)

    try:
        with pytest.raises(TypeError, match="integers"):
            explainer.generate(
                sample,
                target_class=torch.tensor([1.0]),
            )
    finally:
        explainer.close()

def test_gradcam_context_manager_removes_hooks(model):
    target_layer = model.cnn[-2]

    forward_hooks_before = len(target_layer._forward_hooks)
    backward_hooks_before = len(target_layer._backward_hooks)

    with HybridGradCAM(model) as explainer:
        assert explainer._closed is False
        assert len(target_layer._forward_hooks) == forward_hooks_before + 1
        assert len(target_layer._backward_hooks) == backward_hooks_before + 1

    assert explainer._closed is True
    assert len(target_layer._forward_hooks) == forward_hooks_before
    assert len(target_layer._backward_hooks) == backward_hooks_before


def test_gradcam_close_is_idempotent(model):
    explainer = HybridGradCAM(model)

    explainer.close()
    explainer.close()

    assert explainer._closed is True


def test_gradcam_rejects_generation_after_close(model, sample):
    explainer = HybridGradCAM(model)
    explainer.close()

    with pytest.raises(RuntimeError, match="after close"):
        explainer.generate(sample)

