"""Extract geometric features from football pitch segmentation."""

from typing import ClassVar

import cv2
import numpy as np


class PitchLandmarkDetector:
    """Extract pitch boundaries, contours and line candidates."""

    CLASS_NAMES: ClassVar[list[str]] = [
        "FullField",
        "CircleCentral",
        "BigRect",
        "CircleSide",
        "SmallRect",
        "Goal",
    ]

    def __init__(
        self,
        field_threshold=0.5,
        region_threshold=0.5,
        min_line_length=35,
    ):
        self.field_threshold = field_threshold
        self.region_threshold = region_threshold
        self.min_line_length = min_line_length

    def _to_numpy(self, probabilities):
        """Convert PyTorch predictions or arrays into NumPy format."""

        if hasattr(probabilities, "detach"):
            probabilities = probabilities.detach().cpu().numpy()

        probabilities = np.asarray(probabilities)

        if probabilities.ndim == 4:
            probabilities = probabilities[0]

        if probabilities.ndim != 3 or probabilities.shape[0] != 6:
            raise ValueError(
                "Expected segmentation predictions with shape (6, H, W)."
            )

        return probabilities

    def extract(self, probabilities):
        """Extract geometric evidence from segmentation predictions."""

        probabilities = self._to_numpy(probabilities)

        field_mask = (
            probabilities[0] >= self.field_threshold
        ).astype(np.uint8) * 255

        contours, _ = cv2.findContours(
            field_mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        boundary = (
            max(contours, key=cv2.contourArea)
            if contours else None
        )

        region_masks = {}
        region_contours = {}

        for index, name in enumerate(self.CLASS_NAMES[1:], start=1):
            mask = (
                probabilities[index] >= self.region_threshold
            ).astype(np.uint8) * 255

            contours, _ = cv2.findContours(
                mask,
                cv2.RETR_LIST,
                cv2.CHAIN_APPROX_SIMPLE,
            )

            region_masks[name] = mask
            region_contours[name] = contours

        line_segments = {}

        for name, mask in region_masks.items():
            edges = cv2.Canny(mask, 50, 150)

            lines = cv2.HoughLinesP(
                edges,
                rho=1,
                theta=np.pi / 180,
                threshold=25,
                minLineLength=self.min_line_length,
                maxLineGap=15,
            )

            segments = []

            if lines is not None:
                lines = np.asarray(lines).reshape(-1, 4)

                for x1, y1, x2, y2 in lines:
                    segments.append(
                        (int(x1), int(y1), int(x2), int(y2))
                    )

            line_segments[name] = segments

        return {
            "field_mask": field_mask,
            "boundary": boundary,
            "region_masks": region_masks,
            "region_contours": region_contours,
            "line_segments": line_segments,
        }
