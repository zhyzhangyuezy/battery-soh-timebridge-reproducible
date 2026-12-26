"""Run the paper's optimizer, ablation, baseline, or extraction workflow."""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
COMMANDS = {
    "optimize": ("optimizer_comparison", "main"),
    "ablation": ("optimizer_comparison", "ablation_main"),
    "baselines": ("baseline_comparison", "main"),
    "extract": ("data_protocol", "extract_main"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument("command", choices=COMMANDS)
    if len(sys.argv) < 2 or sys.argv[1] in {"-h", "--help"}:
        print("Usage: python scripts/run.py {optimize|ablation|baselines|extract} [options]")
        print("Use '<command> --help' to see that workflow's options.")
        return
    command = parser.parse_args(sys.argv[1:2]).command
    sys.argv = [sys.argv[0], *sys.argv[2:]]
    module_name, function_name = COMMANDS[command]
    getattr(importlib.import_module(module_name), function_name)()


if __name__ == "__main__":
    main()
