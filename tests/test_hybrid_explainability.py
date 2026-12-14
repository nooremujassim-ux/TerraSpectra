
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
