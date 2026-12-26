"""Dung Beetle Optimizer (DBO), bounded unit-cube implementation.

Four groups implement ball rolling/dancing, reproduction, foraging and stealing.
Uses remembered personal/global bests. Initial population evaluation is generation 1;
the total evaluation budget matches whale_optimize: population * iterations.
"""

from __future__ import annotations

import numpy as np


def dung_beetle_optimize(objective, dimensions, population=16, iterations=15, seed=2026,
                         initial_position=None, on_evaluation=None, initial_positions=None,
                         early_stop_patience=None, early_stop_min_iterations=1,
                         early_stop_min_delta=0.0, adaptive_stagnation_patience=None,
                         preserve_elite=False, perturb_fraction=0.25,
                         on_generation=None):
    """Minimize on the unit cube; optional stagnation recovery preserves the best candidate."""
    if dimensions < 1 or population < 4 or iterations < 1:
        raise ValueError("DBO requires dimensions >= 1, population >= 4 and iterations >= 1")
    if (early_stop_patience is not None and early_stop_patience < 1 or
            early_stop_min_iterations < 1 or early_stop_min_delta < 0 or
            not np.isfinite(early_stop_min_delta)):
        raise ValueError("Invalid DBO early stopping settings")
    if (adaptive_stagnation_patience is not None and
            (adaptive_stagnation_patience < 1 or not preserve_elite)):
        raise ValueError("Adaptive perturbation requires a positive patience and elite preservation")
    if not 0 < perturb_fraction < 1:
        raise ValueError("perturb_fraction must be between 0 and 1")
    rng = np.random.default_rng(seed)
    positions = rng.random((population, dimensions))
    if initial_positions is not None:
        supplied = np.asarray(initial_positions, dtype=float)
        if supplied.shape != positions.shape or not np.isfinite(supplied).all():
            raise ValueError("initial_positions must be a finite population-by-dimensions array")
        positions = np.clip(supplied, 0, 1)
    if initial_position is not None:
        initial = np.asarray(initial_position, dtype=float)
        if initial.shape != (dimensions,) or not np.isfinite(initial).all():
            raise ValueError("initial_position must be a finite vector of the search dimension")
        positions[0] = np.clip(initial, 0, 1)
    previous = positions.copy()
    personal_positions = positions.copy()
    personal_scores = np.full(population, np.inf)
    best_position, best_score = None, float("inf")
    last_meaningful_best, stale_generations = float("inf"), 0
    rolling = max(1, int(round(0.20 * population)))
    reproduction = max(1, int(round(0.20 * population)))
    foraging = max(1, int(round(0.25 * population)))
    # Reserve at least one individual for every behavior for small populations.
    foraging = min(foraging, population - rolling - reproduction - 1)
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
            if on_evaluation is not None:
                on_evaluation(generation + 1, individual + 1, score, best_score)
        if best_position is None:
            raise RuntimeError("DBO has no candidate with finite validation fitness")
        if last_meaningful_best - best_score > early_stop_min_delta:
            last_meaningful_best, stale_generations = best_score, 0
        else:
            stale_generations += 1
        if (early_stop_patience is not None and
                generation + 1 >= early_stop_min_iterations and
                stale_generations >= early_stop_patience):
            break
        if generation == iterations - 1:
            break
        old = positions.copy()
        local_best = old[int(np.argmin(scores))].copy()
        worst = old[int(np.argmax(scores))].copy()
        radius = 1 - (generation + 1) / iterations
        breeding_low = np.clip(local_best * (1 - radius), 0, 1)
        breeding_high = np.clip(local_best * (1 + radius), 0, 1)
        forage_low = np.clip(best_position * (1 - radius), 0, 1)
        forage_high = np.clip(best_position * (1 + radius), 0, 1)
        elite_index = int(np.argmin(scores)) if preserve_elite else None
        for i in range(population):
            if i == elite_index:
                positions[i] = best_position.copy()
                continue
            if i < rolling:
                if rng.random() < 0.9:
                    sign = 1.0 if rng.random() > 0.1 else -1.0
                    proposal = old[i] + 0.1 * sign * previous[i] + 0.3 * np.abs(old[i] - worst)
                else:
                    angle = int(rng.integers(0, 180))
                    proposal = (old[i] if angle in (0, 90) else
                                old[i] + np.tan(np.deg2rad(angle)) * np.abs(old[i] - previous[i]))
            elif i < rolling + reproduction:
                proposal = (local_best + rng.random(dimensions) * (old[i] - breeding_low)
                            + rng.random(dimensions) * (old[i] - breeding_high))
                proposal = np.clip(proposal, breeding_low, breeding_high)
            elif i < rolling + reproduction + foraging:
                proposal = (personal_positions[i] + rng.normal() * (personal_positions[i] - forage_low)
                            + rng.random(dimensions) * (personal_positions[i] - forage_high))
            else:
                proposal = best_position + 0.5 * rng.normal(size=dimensions) * (
                    np.abs(old[i] - local_best) + np.abs(old[i] - best_position))
            positions[i] = np.clip(proposal, 0, 1)
        perturbed = 0
        if (adaptive_stagnation_patience is not None and
                stale_generations >= adaptive_stagnation_patience and
                stale_generations % adaptive_stagnation_patience == 0):
            candidates = [i for i in np.argsort(scores)[::-1] if i != elite_index]
            perturbed = min(len(candidates), max(1, int(np.ceil(population * perturb_fraction))))
            progress = (generation + 1) / iterations
            scale = 0.02 + 0.28 * (1 - progress) * min(
                1.0, stale_generations / (2 * adaptive_stagnation_patience))
            for i in candidates[:perturbed]:
                positions[i] = np.clip(best_position + scale * rng.normal(size=dimensions), 0, 1)
        if on_generation is not None:
            on_generation(generation + 1, best_score, stale_generations, perturbed)
        previous = old
    return best_position, best_score
