"""Fail-closed eligibility for prospective ball training; never rewrites ledgers."""

import re
from collections import Counter, defaultdict
from collections.abc import Mapping


def audit_training_sources(records, consumed_hashes=()):
    """Propagate reservation/leakage across byte aliases and same-match groups."""
    rows = [dict(r) for r in records]
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(i, j):
        parent[find(i)] = find(j)

    for field in ("sha256", "source_group"):
        seen = {}
        for i, row in enumerate(rows):
            value = row.get(field)
            if value:
                if value in seen:
                    join(i, seen[value])
                seen[value] = i
    groups = defaultdict(list)
    for i in range(len(rows)):
        groups[find(i)].append(i)
    decisions = []
    conflicts = []
    for members in groups.values():
        splits = {rows[i].get("partition") for i in members}
        blocked = any(s not in {"development", "training"} for s in splits)
        consumed = any(rows[i].get("sha256") in consumed_hashes for i in members)
        leakage = len(splits) > 1
        if leakage:
            conflicts.append(
                {
                    "records": members,
                    "splits": sorted(str(s) for s in splits),
                    "status": "cross-partition connected source group; review required",
                }
            )
        for i in members:
            row = rows[i]
            reasons = []
            if not re.fullmatch("[0-9a-f]{64}", str(row.get("sha256", ""))):
                reasons.append("missing_or_invalid_source_sha256")
            if not row.get("filename") or not row.get("source_group"):
                reasons.append("missing_source_metadata")
            if row.get("group_confirmed") is not True:
                reasons.append("unconfirmed_match_group")
            if blocked:
                reasons.append("reserved_or_unknown_partition_in_connected_group")
            if consumed:
                reasons.append("consumed_evaluation_in_connected_group")
            if leakage:
                reasons.append("cross_partition_leakage_or_historical_change")
            if row.get("label_status") != "human_verified":
                reasons.append("labels_unverified_or_missing")
            if row.get("label_format") != "native_ball_xyxy":
                reasons.append("native_ball_box_format_unconfirmed")
            terms = row.get("terms", {})
            if not isinstance(terms, Mapping):
                terms = {}
            if terms.get("data") != "verified_training_allowed":
                reasons.append("data_training_terms_unverified")
            if terms.get("model") not in {
                "verified_training_allowed",
                "not_applicable_from_scratch",
            }:
                reasons.append("model_training_terms_unverified")
            decisions.append(
                {
                    "record_index": i,
                    "source": row,
                    "eligible": not reasons,
                    "reasons": reasons,
                }
            )
    aliases = defaultdict(set)
    for row in rows:
        if row.get("sha256"):
            aliases[row["sha256"]].add(row.get("filename"))
    return {
        "records": len(rows),
        "unique_hashes": len(aliases),
        "connected_groups": len(groups),
        "hash_aliases": {
            k: sorted(v, key=str) for k, v in aliases.items() if len(v) > 1
        },
        "conflicts": conflicts,
        "decisions": sorted(decisions, key=lambda d: d["record_index"]),
        "blocker_counts": dict(Counter(r for d in decisions for r in d["reasons"])),
        "eligible": [d["source"] for d in decisions if d["eligible"]],
    }
