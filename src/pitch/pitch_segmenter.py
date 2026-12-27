
"""Load the SoccerNet model and generate football pitch segmentation masks."""

import torch
from torchvision.models.segmentation import deeplabv3_resnet50


class PitchSegmenter:
    """Segment the football pitch and its main markings."""

    def __init__(self, model_path="models/snapshot.ckpt", device=None):

        # Select the available processing device.
        self.device = device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # Rebuild the SoccerNet segmentation architecture.
        self.model = deeplabv3_resnet50(
            weights=None,
            weights_backbone=None,
            num_classes=6
        )

        # Load the saved model parameters.
        checkpoint = torch.load(
            model_path,
            map_location=self.device,
            weights_only=False
        )

        # Remove the training wrapper prefix from parameter names.
        state_dict = checkpoint["state_dict"]
        state_dict = {
            key.replace("model.", "", 1): value
            for key, value in state_dict.items()
            if key.startswith("model.")
        }

        self.model.load_state_dict(state_dict, strict=True)
        self.model.to(self.device)
        self.model.eval()

        # SoccerNet segmentation classes.
        self.class_names = [
            "FullField",
            "CircleCentral",
            "BigRect",
            "CircleSide",
            "SmallRect",
            "Goal"
        ]

    @torch.no_grad()
    def predict(self, image_tensor):
        """Generate six pitch segmentation probability maps."""

        image_tensor = image_tensor.to(self.device)

        output = self.model(image_tensor)["out"]

        # The model uses independent sigmoid probabilities.
        probabilities = torch.sigmoid(output)

        return probabilities
