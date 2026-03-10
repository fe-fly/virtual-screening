"""Pocket detection via p2rank."""

import subprocess
import os
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List

logger = logging.getLogger(__name__)

PRANK = os.environ.get("PRANK_BIN", os.path.expanduser("~/.local/bin/prank"))


@dataclass
class Pocket:
    rank: int
    score: float
    probability: float
    center_x: float
    center_y: float
    center_z: float
    size_x: float = 30.0
    size_y: float = 30.0
    size_z: float = 30.0


def detect_pockets(receptor_pdb: str, out_dir: str, top_n: int = 1) -> List[Pocket]:
    """Run p2rank on receptor_pdb and return top_n pockets."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    receptor_pdb = str(Path(receptor_pdb).resolve())

    cmd = [
        PRANK, "predict",
        "-f", receptor_pdb,
        "-o", str(out_dir),
        "-threads", "4",
        "-log_to_console", "0",
    ]
    logger.info("Running p2rank: %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"p2rank failed: {result.stderr}")

    # Parse predictions CSV
    pdb_name = Path(receptor_pdb).stem
    pred_csv = out_dir / f"{pdb_name}.pdb_predictions.csv"
    if not pred_csv.exists():
        # Also try without .pdb suffix
        pred_csv = out_dir / f"{pdb_name}_predictions.csv"

    pockets = _parse_p2rank_csv(pred_csv)
    return pockets[:top_n]


def _parse_p2rank_csv(csv_path: Path) -> List[Pocket]:
    """Parse p2rank predictions CSV into Pocket objects."""
    pockets = []
    if not csv_path.exists():
        raise FileNotFoundError(f"p2rank output not found: {csv_path}")

    with open(csv_path) as f:
        lines = f.readlines()

    # Skip header
    for i, line in enumerate(lines):
        if i == 0:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 9:
            continue
        try:
            pockets.append(Pocket(
                rank=int(parts[0]),
                score=float(parts[3]),
                probability=float(parts[4]),
                center_x=float(parts[5]),
                center_y=float(parts[6]),
                center_z=float(parts[7]),
            ))
        except (ValueError, IndexError):
            continue
    return pockets
