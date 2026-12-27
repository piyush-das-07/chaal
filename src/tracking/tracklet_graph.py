"""Minimum-cost path cover over chronological tracklets, with traceable local IDs."""

import numpy as np
from scipy.optimize import linear_sum_assignment


def path_cover(nodes, edge_cost, birth_cost=0.8, margin=0.08):
    n = len(nodes)
    if not n:
        return {"links": [], "components": {}}
    keys = [p["key"] for p in nodes]
    if len(set(keys)) != n:
        raise ValueError("Tracklet keys must be unique")
    costs = np.full((n, n), np.inf)
    for i, a in enumerate(nodes):
        for j, b in enumerate(nodes):
            if a["end"] >= b["start"] or a["shot"] != b["shot"]:
                continue
            value = edge_cost(a, b)
            if value is not None and np.isfinite(value):
                costs[i, j] = value
    sources, targets = linear_sum_assignment(
        np.column_stack([costs, np.full((n, n), birth_cost)])
    )
    links = []
    parent = {key: key for key in keys}
    for i, j in zip(sources, targets, strict=True):
        if j >= n or costs[i, j] >= birth_cost:
            continue
        runner = min(
            np.delete(costs[i], j).min(initial=birth_cost),
            np.delete(costs[:, j], i).min(initial=birth_cost),
        )
        if runner - costs[i, j] < margin:
            continue
        links.append({"from": keys[i], "to": keys[j], "cost": float(costs[i, j])})
    # Chronology makes a directed acyclic graph. One incoming and outgoing
    # edge per node gives paths, not branches. Keep all original keys.
    for link in sorted(links, key=lambda r: nodes[keys.index(r["to"])]["start"]):
        parent[link["to"]] = parent[link["from"]]
    return {"links": links, "components": parent}
