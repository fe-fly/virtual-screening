"""Generate ranked results report for virtual screening."""

import csv
import json
import logging
from pathlib import Path
from typing import List, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class VSHit:
    rank: int
    name: str
    smiles: str
    score: float  # kcal/mol
    pdbqt_out: str


def generate_report(
    docking_results,  # List[DockingResult]
    smiles_map: dict,  # {name: smiles}
    out_dir: str,
    top_n: Optional[int] = None,
) -> str:
    """Generate ranked CSV + JSON summary. Returns path to CSV."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Sort by score (lower = better for vina)
    sorted_results = sorted(
        [r for r in docking_results if r.success],
        key=lambda r: r.score,
    )

    if top_n is not None:
        sorted_results = sorted_results[:top_n]

    hits = [
        VSHit(
            rank=i + 1,
            name=r.ligand_name,
            smiles=smiles_map.get(r.ligand_name, ""),
            score=r.score,
            pdbqt_out=r.pdbqt_out,
        )
        for i, r in enumerate(sorted_results)
    ]

    # Write ranked CSV
    csv_path = out_dir / "results.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Rank", "Name", "SMILES", "Score (kcal/mol)", "Pose File"])
        for h in hits:
            writer.writerow([h.rank, h.name, h.smiles, f"{h.score:.3f}", h.pdbqt_out])

    # Write JSON summary
    summary = {
        "total_docked": len(docking_results),
        "successful": len(hits),
        "top_hit": {
            "name": hits[0].name,
            "score": hits[0].score,
            "smiles": hits[0].smiles,
        } if hits else None,
        "hits": [
            {"rank": h.rank, "name": h.name, "score": h.score, "smiles": h.smiles}
            for h in hits[:10]  # Top 10 in summary
        ],
    }
    json_path = out_dir / "summary.json"
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    logger.info("Report written: %s", csv_path)
    return str(csv_path)
