"""DBO with a distinct historical elite archive guiding only stealing.

All other updates follow dung_beetle_optimizer.py. No stagnation perturbation, random
restart, elite population replacement or optimizer early stopping is added.
"""

from __future__ import annotations

import numpy as np


def multi_elite_dung_beetle_optimize(
    objective, dimensions, population=8, iterations=12, seed=2004, *,
    initial_positions=None, elite_size=3, position_key=None, on_generation=None,
):
    """Minimize on [0,1]^D with exactly population*iterations evaluations.

The archive stores the best `elite_size` distinct evaluated candidates.
`position_key` should identify the decoded hyperparameters, including any
conditional constraints. Rank weights K,K-1,...,1 determine guide selection.
A separate RNG chooses the guide, leaving the original update RNG unchanged.
For elite_size=1, every proposal matches the original non-adaptive optimizer.
"""
    if dimensions < 1 or population < 4 or iterations < 1 or not 1 <= elite_size <= population:
        raise ValueError("Require D>=1, population>=4, iterations>=1, 1<=elite_size<=population")
    rng = np.random.default_rng(seed)
    guide_rng = np.random.default_rng(np.random.SeedSequence([seed, 7361]))
    positions = rng.random((population, dimensions))
    if initial_positions is not None:
        supplied = np.asarray(initial_positions, dtype=float)
        if supplied.shape != positions.shape or not np.isfinite(supplied).all():
            raise ValueError("initial_positions must be a finite population-by-dimensions array")
        positions = np.clip(supplied, 0, 1).copy()
    key_for = position_key or (lambda position: tuple(float(value) for value in position))
    archive = []
    previous = positions.copy()
    personal_positions = positions.copy()
    personal_scores = np.full(population, np.inf)
    best_position, best_score = None, float("inf")
    rolling = max(1, int(round(.20 * population)))
    reproduction = max(1, int(round(.20 * population)))
    foraging = min(max(1, int(round(.25 * population))), population - rolling - reproduction - 1)

    for generation in range(iterations):
        scores = np.full(population, np.inf)
        for individual, position in enumerate(positions):
            score = float(objective(position.copy()))
            if not np.isfinite(score):
                score = float("inf")
            scores[individual] = score
            if score < personal_scores[individual]:
                personal_scores[individual] = score
                personal_positions[individual] = position.copy()
            if score < best_score:
                best_position, best_score = position.copy(), score
            if np.isfinite(score):
                key = key_for(position.copy())
                existing = next((item for item in archive if item["key"] == key), None)
                if existing is None:
                    archive.append({"key": key, "position": position.copy(), "score": score})
                elif score < existing["score"]:
                    existing.update(position=position.copy(), score=score)
                archive.sort(key=lambda item: item["score"])
                archive = archive[:elite_size]
        if best_position is None:
            raise RuntimeError("DBO has no candidate with finite validation fitness")
        weights = np.arange(len(archive), 0, -1, dtype=float)
        probabilities = weights / weights.sum()
        event = {
            "generation": generation + 1, "best_validation_rmse": best_score,
            "elites": [{"rank": index + 1, "key": item["key"],
                        "position": item["position"].tolist(), "validation_rmse": item["score"],
                        "selection_probability": float(probabilities[index])}
                       for index, item in enumerate(archive)],
            "stealing_guidance": [],
        }
        if generation == iterations - 1:
            if on_generation is not None:
                on_generation(event)
            break
        old = positions.copy()
        local_best = old[int(np.argmin(scores))].copy()
        worst = old[int(np.argmax(scores))].copy()
        radius = 1 - (generation + 1) / iterations
        breeding_low = np.clip(local_best * (1 - radius), 0, 1)
        breeding_high = np.clip(local_best * (1 + radius), 0, 1)
        forage_low = np.clip(best_position * (1 - radius), 0, 1)
        forage_high = np.clip(best_position * (1 + radius), 0, 1)
        for individual in range(population):
            if individual < rolling:
                if rng.random() < .9:
                    sign = 1.0 if rng.random() > .1 else -1.0
                    proposal = old[individual] + .1 * sign * previous[individual] + .3 * np.abs(old[individual] - worst)
                else:
                    angle = int(rng.integers(0, 180))
                    proposal = (old[individual] if angle in (0, 90) else
                                old[individual] + np.tan(np.deg2rad(angle)) * np.abs(old[individual] - previous[individual]))
            elif individual < rolling + reproduction:
                proposal = (local_best + rng.random(dimensions) * (old[individual] - breeding_low)
                            + rng.random(dimensions) * (old[individual] - breeding_high))
                proposal = np.clip(proposal, breeding_low, breeding_high)
            elif individual < rolling + reproduction + foraging:
                proposal = (personal_positions[individual]
                            + rng.normal() * (personal_positions[individual] - forage_low)
                            + rng.random(dimensions) * (personal_positions[individual] - forage_high))
            else:
                rank = int(guide_rng.choice(len(archive), p=probabilities)) if len(archive) > 1 else 0
                guide = archive[rank]
                reference = guide["position"]
                proposal = reference + .5 * rng.normal(size=dimensions) * (
                    np.abs(old[individual] - local_best) + np.abs(old[individual] - reference))
                event["stealing_guidance"].append({
                    "generation": generation + 2, "individual": individual + 1,
                    "elite_rank": rank + 1, "elite_key": guide["key"],
                    "elite_validation_rmse": guide["score"],
                    "elite_position": reference.tolist(), "proposal": np.clip(proposal, 0, 1).tolist(),
                })
            positions[individual] = np.clip(proposal, 0, 1)
        previous = old
        if on_generation is not None:
            on_generation(event)
    return best_position, best_score
