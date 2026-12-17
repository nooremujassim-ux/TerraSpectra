
import torch
import torch.nn.functional as F


class HybridGradCAM:
    """
    Gradient-based explainability for HyperspectralHybridViT.

    Output shape:
    (batch, spectral_depth, height, width)
    """

    def __init__(self, model):
        self.model = model
        self.activations = None
        self.gradients = None

        self.target_layer = model.cnn[-2]

        self.forward_hook = self.target_layer.register_forward_hook(
            self._save_activations
        )

        self.backward_hook = self.target_layer.register_full_backward_hook(
            self._save_gradients
        )

        self._closed = False

    def __enter__(self):
        if self._closed:
            raise RuntimeError("Cannot reuse a closed Grad-CAM explainer")
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False

    def _save_activations(self, module, inputs, output):
        self.activations = output.detach()

    def _save_gradients(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, inputs, target_class=None):
        if self._closed:
            raise RuntimeError("Cannot generate Grad-CAM after close()")

        if not isinstance(inputs, torch.Tensor):
            raise TypeError("inputs must be a torch.Tensor")

        if inputs.ndim != 5:
            raise ValueError(
                "Expected input shape (batch, 1, bands, height, width)"
            )

        if inputs.shape[0] == 0:
            raise ValueError("Input batch must not be empty")

        expected_shape = (
            1,
            self.model.num_bands,
            self.model.patch_size,
            self.model.patch_size,
        )

        if tuple(inputs.shape[1:]) != expected_shape:
            raise ValueError(
                f"Expected input dimensions {expected_shape}, "
                f"received {tuple(inputs.shape[1:])}"
            )

        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        inputs = inputs.detach().clone().requires_grad_(True)

        outputs = self.model(inputs)

        num_classes = outputs.shape[1]

        if target_class is None:
            target_class = outputs.argmax(dim=1)

        elif isinstance(target_class, int):
            target_class = torch.full(
                (inputs.shape[0],),
                target_class,
                device=inputs.device,
                dtype=torch.long,
            )

        elif isinstance(target_class, torch.Tensor):
            if target_class.ndim != 1:
                raise ValueError(
                    "target_class tensor must be one-dimensional"
                )

            if target_class.shape[0] != inputs.shape[0]:
                raise ValueError(
                    "target_class batch size must match input batch size"
                )

            if target_class.dtype not in (
                torch.int8,
                torch.int16,
                torch.int32,
                torch.int64,
                torch.uint8,
            ):
                raise TypeError("target_class tensor must contain integers")

            target_class = target_class.to(
                device=outputs.device,
                dtype=torch.long,
            )

        else:
            raise TypeError(
                "target_class must be an integer or a tensor of integers"
            )

        if torch.any(target_class < 0) or torch.any(target_class >= num_classes):
            raise ValueError(
                f"target_class values must be between 0 and {num_classes - 1}"
            )

        scores = outputs.gather(
            1, target_class.reshape(-1, 1)
        ).sum()

        scores.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture features.")

        weights = self.gradients.mean(
            dim=(2, 3, 4),
            keepdim=True,
        )

        cam = F.relu(
            (weights * self.activations).sum(dim=1)
        )

        # Normalize while preserving spectral-spatial dimensions.
        original_shape = cam.shape

        cam_flat = cam.flatten(1)

        minimum = cam_flat.min(dim=1, keepdim=True)[0]
        maximum = cam_flat.max(dim=1, keepdim=True)[0]

        cam_flat = (
            (cam_flat - minimum)
            / (maximum - minimum).clamp_min(1e-8)
        )

        # Restore (batch, bands, height, width).
        cam = cam_flat.reshape(original_shape)

        return cam.detach()

    def close(self):
        if not self._closed:
            self.forward_hook.remove()
            self.backward_hook.remove()
            self._closed = True
