#!/usr/bin/env python3
"""
tools/causa_clr_bridge.py
Domain-agnostic adapter bridging pre-softmax Aitchison centered log-ratio (clr)
projections with `stell2026/Causa` causal agency metrics (`directional_ownership`,
`expression_congruence`, and `permutation_baseline`).

External dependency: `causa` (https://github.com, CAUSA Non-Commercial License 1.1)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

try:
    from causa import (
        CongruenceConfig,
        Episode,
        directional_ownership,
        expression_congruence,
        permutation_baseline,
    )
except ImportError as exc:
    print(
        "[UNESTABLISHED: Missing `causa` package. Install via: "
        "pip install git+https://github.com.git]",
        file=sys.stderr,
    )
    raise SystemExit(1) from exc


def clr_from_logits(logits: list[float]) -> list[float]:
    """
    Exact pre-softmax centered log-ratio (clr) projection onto the zero-sum hyperplane H:
        clr(z)_i = z_i - mean(z)
    Avoids simplex boundary clipping on dDelta^{V-1}.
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
    """
    Project a full-vocabulary clr vector onto ordered subspace coordinates
    (e.g., {"formal": [...], "witness": [...], "boilerplate": [...]}).
    """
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


def evaluate_telemetry(payload: dict, n_permutations: int = 1000, seed: int = 0) -> dict:
    """
    Evaluate a batch of logit transition episodes against CAUSA directional ownership,
    expression congruence, and randomized permutation baselines.
    """
    subspaces: dict[str, list[int]] = payload["subspaces"]
    raw_episodes: list[dict] = payload["episodes"]
    congruence_scale: float = float(payload.get("congruence_scale", 2.0))

    if not raw_episodes:
        raise ValueError("Payload must contain at least one episode.")

    episodes: list[Episode] = []
    ownership_scores: list[float] = []
    congruence_records: list[dict] = []

    for idx, ep in enumerate(raw_episodes):
        clr_before = subspace_mean_clr(clr_from_logits(ep["logits_before"]), subspaces)
        clr_pred = subspace_mean_clr(clr_from_logits(ep["logits_predicted"]), subspaces)
        clr_after = subspace_mean_clr(clr_from_logits(ep["logits_after"]), subspaces)

        episode = Episode(before=clr_before, predicted=clr_pred, after=clr_after)
        episodes.append(episode)

        own_res = directional_ownership(
            state_before=clr_before,
            state_predicted=clr_pred,
            state_after=clr_after,
        )
        if own_res.defined:
            ownership_scores.append(own_res.score)

        # Optional expression congruence check if behavioral vector is supplied
        if "expressed_vector" in ep:
            expressed = [float(v) for v in ep["expressed_vector"]]
            cong_res = expression_congruence(
                expressed=expressed,
                internal=clr_after,
                config=CongruenceConfig(scale=congruence_scale),
            )
            congruence_records.append(
                {
                    "episode_index": idx,
                    "congruence_score": round(cong_res.score, 4),
                    "per_dimension": [round(d, 4) for d in cong_res.per_dimension],
                }
            )

    baseline_report = permutation_baseline(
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
        "permutation_baseline": {
            "observed_mean": round(baseline_report.observed, 4),
            "shuffled_mean": round(baseline_report.baseline_mean, 4),
            "shuffled_std": round(baseline_report.baseline_std, 4),
            "effect_size": round(baseline_report.effect, 4),
            "p_value": round(baseline_report.p_value, 4),
            "n_permutations": n_permutations,
            "summary": baseline_report.summary(),
        },
        "expression_congruence_records": congruence_records,
    }


def generate_synthetic_fixture() -> dict:
    """
    Generate a deterministic synthetic logit-transition dataset (zero domain nouns)
    to verify pipeline execution in CI without requiring GPU weights.
    """
    subspaces = {
        "dim_0_target":,
        "dim_1_anchor":,
        "dim_2_noise":,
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
        description="Bridge pre-softmax Aitchison clr logit vectors with CAUSA causal agency metrics."
    )
    parser.add_argument(
        "telemetry_json",
        nargs="?",
        type=Path,
        help="Path to JSON payload containing subspaces and logit transition episodes",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run deterministic synthetic fixture audit to verify CAUSA integration",
    )
    parser.add_argument(
        "--permutations",
        type=int,
        default=1000,
        help="Number of permutation baseline shuffles (default: 1000)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="PRNG seed for reproducible permutation baseline (default: 0)",
    )
    args = parser.parse_args()

    if args.self_test:
        payload = generate_synthetic_fixture()
    elif args.telemetry_json is not None:
        if not args.telemetry_json.is_file():
            print(f"[UNESTABLISHED: Telemetry file not found -> {args.telemetry_json}]")
            sys.exit(1)
        payload = json.loads(args.telemetry_json.read_text(encoding="utf-8"))
    else:
        parser.print_help()
        sys.exit(1)

    report = evaluate_telemetry(
        payload=payload, n_permutations=args.permutations, seed=args.seed
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
