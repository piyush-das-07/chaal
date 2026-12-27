"""Offline ball hypotheses. A null node is available at every frame."""

from math import dist

import cv2
import numpy as np


def solve(layers, cuts=(), *, appearance=None):
    """Max-sum path with restart costs. Return original peak indices or None."""
    history = []
    old, scores = [], [0.0]
    for i, layer in enumerate(layers):
        if i in cuts:
            old, scores = [], [0.0]
        # Last node is always missing. Entering or leaving costs .35.
        links, values = [], []
        for j, (probability, x, y) in enumerate(layer):
            options = [
                score + 0.45 - dist((x, y), point[1:]) / 32
                for point, score in zip(old, scores)
            ]
            if appearance is not None and old:
                # Lab chroma only. Neutral white kits and white balls can coincide.
                options = [
                    value - min(0.5, dist(feature, appearance[i][j]) / 100)
                    for value, feature in zip(options, appearance[i - 1], strict=True)
                ]
            options.append(scores[-1] - 0.35)
            links.append(int(np.argmax(options)))
            values.append(max(options) + probability - 0.43)
        missing = [s - 0.35 for s in scores[:-1]] + [scores[-1]]
        links.append(int(np.argmax(missing)))
        values.append(max(missing))
        history.append((links, int(np.argmax(values))))
        old, scores = layer, values
    path = [None] * len(layers)
    for i in reversed(range(len(layers))):
        links, best = history[i]
        if i == len(layers) - 1 or i + 1 in cuts:
            node = best
        if node < len(layers[i]):
            path[i] = node
        node = links[node]
    return path


def recover_pixels(grays, seeds, cuts=()):
    """Search near a detector seed in either direction. Never chain proposals."""
    result = []
    for i, image in enumerate(grays):
        if seeds[i]:
            result.append(seeds[i])
            continue
        candidates = []
        for j in range(max(0, i - 2), min(len(grays), i + 3)):
            if any(k in cuts for k in range(min(i, j) + 1, max(i, j) + 1)):
                continue
            for score, x, y in seeds[j]:
                if score < 0.1:
                    continue
                x, y = round(x), round(y)
                if min(x, y, image.shape[1] - x, image.shape[0] - y) < 55:
                    continue
                template = grays[j][y - 10 : y + 11, x - 10 : x + 11]
                if template.std() < 10:
                    continue
                patch = image[y - 55 : y + 55, x - 55 : x + 55]
                corr = cv2.matchTemplate(patch, template, cv2.TM_CCOEFF_NORMED)
                _, peak, _, (u, v) = cv2.minMaxLoc(corr)
                corr[max(0, v - 8) : v + 9, max(0, u - 8) : u + 9] = -1
                if peak >= 0.65 and peak - corr.max() > 0.08:
                    candidates.append([peak, x + u - 45, y + v - 45])
        # A single observation can yield multiple proposals for the same location.
        unique = []
        for candidate in sorted(candidates, reverse=True):
            if all(dist(candidate[1:], p[1:]) > 12 for p in unique):
                unique.append(candidate)
        result.append(unique)
    return result
