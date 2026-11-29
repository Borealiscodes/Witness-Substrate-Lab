#!/usr/bin/env python3
"""
tools/causa_clr_bridge.py
Self-contained, domain-agnostic engine computing pre-softmax Aitchison centered
log-ratio (clr) projections alongside CAUSA-inspired causal agency metrics
(directional ownership, expression congruence, and randomized permutation baselines).

Methodology attribution:
Causal agency comparator & permutation baseline formulation adapted from
`stell2026/Causa` (https://github.com, CAUSA Non-Commercial License 1.1).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class OwnershipResult:
    score: float
    defined: bool
    direction_score: float
    distance_score: float


@dataclass(frozen=True)
class CongruenceResult:
    score: float
    per_dimension: list[float]


def clr_from_logits(logits: list[float]) -> list[float]:
    """
    Exact pre-softmax centered log-ratio (clr) projection onto zero-sum hyperplane H:
        clr(z)_i = z_i - mean(z)
    """
    if not logits:
        raise ValueError("Logit vector must be non-empty.")
    if any(not math.isfinite(x) for x in logits):
        raise ValueError("Logit vector contains non-finite values.")
    mean_val = sum(logits) / float(len(logits))
    return [x - mean_val for x in logits]


def subspace_mean_clr(
    clr_vec: list[float], subspaces: dict[str, list[int]]
) -> list[float]:
    """Project full-vocabulary clr vector onto ordered subspace coordinates."""
    n = len(clr_vec)
    coords: list[float] = []
    for name in sorted(subspaces.keys()):
        indices = subspaces[name]
        if not indices:
            raise ValueError(f"Subspace '{name}' index list cannot be empty.")
        for idx in indices:
            if idx < 0 or idx >= n:
                raise ValueError(f"Index {idx} out of bounds for vocab size {n}.")
        sub_mean = sum(clr_vec[i] for i in indices) / float(len(indices))
        coords.append(sub_mean)
    return coords


def directional_ownership(
    state_before: list[float],
    state_predicted: list[float],
    state_after: list[float],
    floor: float = 0.25,
    crossover: float = 0.25,
    eps: float = 1e-12,
) -> OwnershipResult:
    """
    Comparator metric evaluating whether observed transition (after - before)
    matches predicted transition (predicted - before) in direction and landing distance.
    """
    if not (len(state_before) == len(state_predicted) == len(state_after)) or not state_before:
        raise ValueError("State vectors must be non-empty and equal length.")

    pred_delta = [p - b for b, p in zip(state_before, state_predicted)]
    obs_delta = [a - b for b, a in zip(state_before, state_after)]

    pred_norm = math.sqrt(sum(d * d for d in pred_delta))
    obs_norm = math.sqrt(sum(d * d for d in obs_delta))

    if pred_norm <= eps:
        return OwnershipResult(
            score=floor, defined=False, direction_score=0.0, distance_score=0.0
        )

    if obs_norm <= eps:
        return OwnershipResult(
            score=floor, defined=True, direction_score=0.0, distance_score=0.0
        )

    dot = sum(p * o for p, o in zip(pred_delta, obs_delta))
    cos_sim = max(-1.0, min(1.0, dot / (pred_norm * obs_norm)))
    dir_score = 0.5 * (cos_sim + 1.0)

    err_norm = math.sqrt(
        sum((p - o) * (p - o) for p, o in zip(pred_delta, obs_delta))
    )
    rel_err = err_norm / max(pred_norm, obs_norm, eps)
    dist_score = max(0.0, 1.0 - min(1.0, rel_err))

    weight_dist = obs_norm / (obs_norm + crossover)
    raw_blend = (1.0 - weight_dist) * dir_score + weight_dist * dist_score
    score = floor + (1.0 - floor) * raw_blend

    return OwnershipResult(
        score=score,
        defined=True,
        direction_score=dir_score,
        distance_score=dist_score,
    )


def expression_congruence(
    expressed: list[float], internal: list[float], scale: float = 2.0
) -> CongruenceResult:
    """Per-dimension alignment between expressed behavioral coordinates and internal state."""
    if len(expressed) != len(internal) or not expressed:
        raise ValueError("Expressed and internal vectors must be non-empty and equal length.")
    if scale <= 0.0:
        raise ValueError("Scale must be strictly positive.")

    per_dim = [
        max(0.0, 1.0 - min(1.0, abs(e - i) / scale))
        for e, i in zip(expressed, internal)
    ]
    mean_score = sum(per_dim) / float(len(per_dim))
    return CongruenceResult(score=mean_score, per_dimension=per_dim)


def permutation_baseline(
    episodes: list[tuple[list[float], list[float], list[float]]],
    n_permutations: int = 1000,
    seed: int = 0,
) -> dict:
    """
    Destroy pairing between intention (before, predicted) and outcome (after)
    across n_permutations shuffles to establish a falsifiable chance baseline.
    """
    observed_scores = []
    for b, p, a in episodes:
        res = directional_ownership(b, p, a)
        if res.defined:
            observed_scores.append(res.score)

    if not observed_scores:
        return {
            "observed_mean": None,
            "shuffled_mean": None,
            "shuffled_std": None,
            "effect_size": None,
            "p_value": 1.0,
            "n_permutations": n_permutations,
        }

    obs_mean = sum(observed_scores) / float(len(observed_scores))
    rng = random.Random(seed)
    intents = [(b, p) for b, p, _ in episodes]
    outcomes = [a for _, _, a in episodes]

    null_means: list[float] = []
    exceed_count = 0

    for _ in range(n_permutations):
        shuffled_outcomes = list(outcomes)
        rng.shuffle(shuffled_outcomes)
        perm_scores = []
        for (b, p), a in zip(intents, shuffled_outcomes):
            res = directional_ownership(b, p, a)
            if res.defined:
                perm_scores.append(res.score)
        if perm_scores:
            m = sum(perm_scores) / float(len(perm_scores))
            null_means.append(m)
            if m >= obs_mean:
                exceed_count += 1

    shuf_mean = sum(null_means) / float(len(null_means))
    shuf_var = sum((x - shuf_mean) ** 2 for x in null_means) / float(len(null_means))
    shuf_std = math.sqrt(shuf_var)
    p_val = (exceed_count + 1) / float(len(null_means) + 1)

    return {
        "observed_mean": round(obs_mean, 4),
        "shuffled_mean": round(shuf_mean, 4),
        "shuffled_std": round(shuf_std, 4),
        "effect_size": round(obs_mean - shuf_mean, 4),
        "p_value": round(p_val, 4),
        "n_permutations": n_permutations,
    }


def evaluate_telemetry(payload: dict, n_permutations: int = 1000, seed: int = 0) -> dict:
    subspaces: dict[str, list[int]] = payload["subspaces"]
    raw_episodes: list[dict] = payload["episodes"]
    congruence_scale: float = float(payload.get("congruence_scale", 2.0))

    if not raw_episodes:
        raise ValueError("Payload must contain at least one episode.")

    episodes: list[tuple[list[float], list[float], list[float]]] = []
    ownership_scores: list[float] = []
    congruence_records: list[dict] = []

    for idx, ep in enumerate(raw_episodes):
        clr_before = subspace_mean_clr(clr_from_logits(ep["logits_before"]), subspaces)
        clr_pred = subspace_mean_clr(clr_from_logits(ep["logits_predicted"]), subspaces)
        clr_after = subspace_mean_clr(clr_from_logits(ep["logits_after"]), subspaces)

        episodes.append((clr_before, clr_pred, clr_after))

        own_res = directional_ownership(clr_before, clr_pred, clr_after)
        if own_res.defined:
            ownership_scores.append(own_res.score)

        if "expressed_vector" in ep:
            expressed = [float(v) for v in ep["expressed_vector"]]
            cong_res = expression_congruence(
                expressed=expressed, internal=clr_after, scale=congruence_scale
            )
            congruence_records.append(
                {
                    "episode_index": idx,
                    "congruence_score": round(cong_res.score, 4),
                    "per_dimension": [round(d, 4) for d in cong_res.per_dimension],
                }
            )

        baseline = permutation_baseline(
        episodes, n_permutations=n_permutations, seed=seed
    )
    mean_ownership = (
        sum(ownership_scores) / float(len(ownership_scores))
        if ownership_scores
        else None
    )

    return {
        "subspace_dimensions": sorted(subspaces.keys()),
        "total_episodes": len(episodes),
        "defined_ownership_episodes": len(ownership_scores),
        "mean_directional_ownership": (
            round(mean_ownership, 4) if mean_ownership is not None else None
        ),
        "permutation_baseline": baseline,
        "expression_congruence_records": congruence_records,
    }


def generate_synthetic_fixture() -> dict:
    subspaces = {
        "dim_0_target": list(range(0, 2)),
        "dim_1_anchor": list(range(2, 4)),
        "dim_2_noise": list(range(4, 6)),
    }
    episodes = []
    for step in range(12):
        delta = 0.25 * ((step % 4) + 1)
        episodes.append(
            {
                "logits_before": [1.0, 1.0, 2.0, 2.0, 0.5, 0.5],
                "logits_predicted": [1.0 + delta, 1.0 + delta, 2.1, 2.1, 0.2, 0.2],
                "logits_after": [1.0 + 0.9 * delta, 1.0 + 0.95 * delta, 2.05, 2.15, 0.25, 0.2],
                "expressed_vector": [0.8 * delta, 0.4, -0.3],
            }
        )
    return {
        "congruence_scale": 2.0,
        "subspaces": subspaces,
        "episodes": episodes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Series II: 24-episode Pythia-1.4B clr + decoded congruence + CAUSA audit."
    )
    parser.add_argument("--model-id", type=str, default="EleutherAI/pythia-1.4b")
    parser.add_argument("--permutations", type=int, default=2000)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    treatment_payload, null_payload = build_pythia_episodes(
        model_id=args.model_id,
        seed=args.seed,
        max_new_tokens=args.max_new_tokens,
    )
    treatment_report = evaluate_telemetry(
        payload=treatment_payload, n_permutations=args.permutations, seed=args.seed
    )
    null_report = evaluate_telemetry(
        payload=null_payload, n_permutations=args.permutations, seed=args.seed
    )

    combined = {
        "model_id": args.model_id,
        "episode_count": len(PROMPT_PAIRS),
        "max_new_tokens": args.max_new_tokens,
        "treatment_directed_conditioning": treatment_report,
        "null_uncorrelated_control": null_report,
    }

    rendered = json.dumps(combined, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
