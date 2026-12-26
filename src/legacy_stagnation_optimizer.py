"""DBO with budget-neutral sparse local perturbation and random restarts.

Without stagnation recovery, updates and RNG draws match dung_beetle_optimizer.py.
Recovery replaces two poor proposals for the NEXT generation; it makes no
extra objective calls. Historical personal/global bests are maintained.
"""

from __future__ import annotations

import numpy as np


def sparse_local_proposal(best, rng, scale):
    """Perturb 2-4 coordinates; reflect continuous coordinates at the bounds."""
    candidate = best.copy()
    count = int(rng.integers(min(2, len(best)), min(4, len(best)) + 1))
    changed = rng.choice(len(best), size=count, replace=False)
    candidate[changed] += scale * rng.normal(size=count)
    candidate[changed] = 1.0 - np.abs(candidate[changed] % 2.0 - 1.0)
    return candidate, [int(index) for index in changed]


def stagnation_dung_beetle_optimize(
    objective, dimensions, population=8, iterations=12, seed=2004, *,
    initial_positions=None, stagnation_patience=3, min_delta=0.0,
    local_proposal=sparse_local_proposal, on_generation=None,
):
    """Minimize an objective on [0,1]^D with exactly population*iterations calls.

After each multiple of `stagnation_patience` consecutive unproductive
generations, replace two poor next-generation proposals: one sparse local
mutation of the best-ever position and one uniform random restart. The best
current individual is excluded from replacement. The step scale decreases
from 0.20 toward 0.03 over the search. No optimizer early stopping or explicit
elite-copying is added. Set patience=None to disable recovery entirely.
"""
    if dimensions < 1 or population < 4 or iterations < 1:
        raise ValueError("Require dimensions >= 1, population >= 4, iterations >= 1")
    if stagnation_patience is not None and stagnation_patience < 1:
        raise ValueError("stagnation_patience must be positive or None")
    if not np.isfinite(min_delta) or min_delta < 0:
        raise ValueError("min_delta must be finite and nonnegative")
    rng = np.random.default_rng(seed)
    positions = rng.random((population, dimensions))
    if initial_positions is not None:
        supplied = np.asarray(initial_positions, dtype=float)
        if supplied.shape != positions.shape or not np.isfinite(supplied).all():
            raise ValueError("initial_positions must be finite population-by-dimensions")
        positions = np.clip(supplied, 0, 1).copy()
    previous = positions.copy()
    personal_positions = positions.copy()
    personal_scores = np.full(population, np.inf)
    best_position, best_score = None, float("inf")
    meaningful_best, stale = float("inf"), 0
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
        if best_position is None:
            raise RuntimeError("DBO has no candidate with finite validation fitness")
        if meaningful_best - best_score > min_delta:
            meaningful_best, stale = best_score, 0
        else:
            stale += 1
        event = {"generation": generation + 1, "best_validation_rmse": best_score,
                 "stale_generations": stale, "next_perturbations": []}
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
                    proposal = (old[individual] + .1 * sign * previous[individual]
                                + .3 * np.abs(old[individual] - worst))
                else:
                    angle = int(rng.integers(0, 180))
                    proposal = (old[individual] if angle in (0, 90) else
                                old[individual] + np.tan(np.deg2rad(angle))
                                * np.abs(old[individual] - previous[individual]))
            elif individual < rolling + reproduction:
                proposal = (local_best + rng.random(dimensions) * (old[individual] - breeding_low)
                            + rng.random(dimensions) * (old[individual] - breeding_high))
                proposal = np.clip(proposal, breeding_low, breeding_high)
            elif individual < rolling + reproduction + foraging:
                proposal = (personal_positions[individual]
                            + rng.normal() * (personal_positions[individual] - forage_low)
                            + rng.random(dimensions) * (personal_positions[individual] - forage_high))
            else:
                proposal = best_position + .5 * rng.normal(size=dimensions) * (
                    np.abs(old[individual] - local_best) + np.abs(old[individual] - best_position))
            positions[individual] = np.clip(proposal, 0, 1)
        previous = old

        if (stagnation_patience is not None and stale >= stagnation_patience
                and stale % stagnation_patience == 0):
            protected = int(np.argmin(scores))
            poorest = [int(index) for index in np.argsort(scores)[::-1] if index != protected][:2]
            scale = .03 + .17 * (1 - (generation + 1) / iterations)
            local, changed = local_proposal(best_position.copy(), rng, scale)
            local = np.asarray(local, dtype=float)
            if local.shape != (dimensions,) or not np.isfinite(local).all():
                raise ValueError("Invalid local proposal")
            proposals = (np.clip(local, 0, 1), rng.random(dimensions))
            for index, proposal, kind, indices in zip(
                poorest, proposals, ("local_perturbation", "uniform_restart"),
                (changed, list(range(dimensions))),
            ):
                positions[index] = proposal
                # Restart the replaced beetle's own memory/momentum, while
                # retaining the optimizer's historical global best.
                personal_scores[index] = np.inf
                personal_positions[index] = proposal.copy()
                previous[index] = proposal.copy()
                event["next_perturbations"].append({
                    "generation": generation + 2, "individual": index + 1,
                    "kind": kind, "scale": scale if kind == "local_perturbation" else None,
                    "changed_dimension_indices": [int(value) for value in indices],
                    "position": proposal.tolist(),
                })
        if on_generation is not None:
            on_generation(event)
    return best_position, best_score
