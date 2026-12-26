"""Exclude an isolated final observation using cycle continuity alone.

This is a dataset-boundary rule, not an SOH outlier detector. It checks only
the final record, once, and never removes an interior record or a multi-row
terminal segment. Cycle numbers measure cycles, not elapsed calendar time.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


GAP_THRESHOLD_CYCLES = 30


def filter_terminal_gap(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Return a copy, removing the last row iff its preceding gap exceeds 30.

    No battery identifier, SOH value, health factor, or model score is used.
    Input order must already be chronological; sorting could hide bad input.
    """
    if "cycle" not in frame.columns:
        raise ValueError("A cycle column is required")
    cycles = pd.to_numeric(frame["cycle"], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(cycles).all() or not np.equal(cycles, np.floor(cycles)).all():
        raise ValueError("Cycle numbers must be finite integers")
    if np.any(np.diff(cycles) <= 0):
        raise ValueError("Cycle numbers must be unique and strictly increasing")

    previous = int(cycles[-2]) if len(cycles) >= 2 else None
    final = int(cycles[-1]) if len(cycles) else None
    gap = final - previous if previous is not None else None
    remove = gap is not None and gap > GAP_THRESHOLD_CYCLES
    cleaned = frame.iloc[:-1] if remove else frame
    audit = {
        "method": "isolated_terminal_cycle_gap_v1",
        "automatic": True,
        "gap_threshold_cycles": GAP_THRESHOLD_CYCLES,
        "comparison": ">",
        "scope": "final row only; single pass; no recursive removal",
        "uses_SOH_or_health_factors": False,
        "uses_model_metrics": False,
        "uses_battery_id_or_cycle_id_allowlist": False,
        "source_rows": len(frame),
        "accepted_rows": len(cleaned),
        "previous_cycle": previous,
        "source_last_cycle": final,
        "terminal_gap_cycles": gap,
        "missing_intermediate_cycles": gap - 1 if gap is not None else None,
        "removed_cycles": [final] if remove else [],
        "reason": "isolated_final_record_after_long_cycle_gap" if remove else None,
    }
    return cleaned.copy().reset_index(drop=True), audit
