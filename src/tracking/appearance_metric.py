"""Unlabelled gallery metric controls; not a learned football identity model."""

import numpy as np
from sklearn.covariance import LedoitWolf


def normalize(vector):
    values = np.asarray(vector, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Use a finite feature vector")
    length = np.linalg.norm(values)
    return values / length if length > 1e-10 else None


class GalleryMetric:
    """Separate cosine scale changes from centring/shrinkage-whitening effects.

    Fit only an unlabelled, earlier gallery. Distances are divided by the median
    between-gallery-vector cosine distance, excluding zero distances. The scale
    is an empirical reference, not a probability or supervised acceptance gate.
    """

    def __init__(self, mode="raw", scaled=True):
        if mode not in {"raw", "center", "whiten"}:
            raise ValueError("Unknown metric representation")
        self.mode, self.scaled = mode, scaled
        self.mean = self.whitener = self.dimensions = None
        self.shrinkage = None
        self.scale = 1.

    def fit(self, gallery):
        values = np.asarray(gallery, dtype=float)
        if values.ndim != 2 or len(values) < 4 or not np.isfinite(values).all():
            raise ValueError("Need at least four finite gallery vectors")
        rows = [normalize(v) for v in values]
        if any(v is None for v in rows):
            raise ValueError("Zero gallery vectors have no appearance evidence")
        rows = np.stack(rows)
        self.dimensions = rows.shape[1]
        self.mean = rows.mean(axis=0)
        if self.mode == "whiten":
            model = LedoitWolf().fit(rows)
            self.shrinkage = float(model.shrinkage_)
            eigenvalues, eigenvectors = np.linalg.eigh(model.covariance_)
            floor = max(float(eigenvalues.max()) * 1e-8, 1e-12)
            self.whitener = (eigenvectors / np.sqrt(np.maximum(eigenvalues, floor))) @ eigenvectors.T
        transformed = [self.transform(v) for v in rows]
        distances = [max(0., 1-float(a @ b)) for i, a in enumerate(transformed)
                     if a is not None for b in transformed[i+1:] if b is not None]
        nonzero = [d for d in distances if d > 1e-10]
        if not nonzero:
            raise ValueError("Gallery has no nonzero appearance separation")
        self.scale = float(np.median(nonzero)) if self.scaled else 1.
        return self

    def transform(self, vector):
        if self.dimensions is None:
            raise ValueError("Fit the metric before use")
        values = normalize(vector)
        if values is None:
            return None
        if len(values) != self.dimensions:
            raise ValueError("Feature dimensions differ from gallery")
        if self.mode != "raw":
            values = values - self.mean
        if self.mode == "whiten":
            values = values @ self.whitener
        return normalize(values)

    def distance(self, first, second):
        if first is None or second is None:
            return None
        a, b = self.transform(first), self.transform(second)
        return None if a is None or b is None else max(0., 1-float(a @ b)) / self.scale
