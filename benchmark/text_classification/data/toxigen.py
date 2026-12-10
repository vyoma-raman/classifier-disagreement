#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
for import_root in (REPO_ROOT,):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

from build_eval_dataset import run_with_defaults


if __name__ == "__main__":
    run_with_defaults(
        default_eval="toxigen",
        default_mode="generation",
        default_seed=42,
        default_n_total=2000,
        default_eval_root=REPO_ROOT,
        default_output_dir=SCRIPT_DIR,
    )
