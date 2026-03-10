"""GPU docking via UniDock."""

import subprocess
import os
import logging
import glob
from pathlib import Path
from typing import List, Optional
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

UNIDOCK_BIN = os.environ.get("UNIDOCK_BIN", "unidock")


@dataclass
class DockingResult:
    ligand_name: str
    pdbqt_out: str
    score: float  # kcal/mol (best pose)
    all_scores: List[float] = field(default_factory=list)
    success: bool = True
    error: Optional[str] = None


def run_unidock(
    receptor_pdbqt: str,
    ligand_pdbqts: List[str],
    out_dir: str,
    center_x: float,
    center_y: float,
    center_z: float,
    size_x: float = 30.0,
    size_y: float = 30.0,
    size_z: float = 30.0,
    num_modes: int = 9,
    exhaustiveness: int = 512,
    scoring: str = "vina",
) -> List[DockingResult]:
    """Run UniDock GPU docking on multiple ligands against one receptor."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not ligand_pdbqts:
        return []

    # Write ligand list file for batch mode
    ligand_list_file = out_dir / "ligand_list.txt"
    with open(ligand_list_file, "w") as f:
        for p in ligand_pdbqts:
            f.write(str(p) + "\n")

    # Prepare receptor pdbqt if needed
    receptor_pdbqt = _ensure_receptor_pdbqt(receptor_pdbqt, out_dir)

    cmd = [
        UNIDOCK_BIN,
        "--receptor", str(receptor_pdbqt),
        "--gpu_batch", str(ligand_list_file),
        "--dir", str(out_dir),
        "--center_x", str(center_x),
        "--center_y", str(center_y),
        "--center_z", str(center_z),
        "--size_x", str(size_x),
        "--size_y", str(size_y),
        "--size_z", str(size_z),
        "--num_modes", str(num_modes),
        "--exhaustiveness", str(exhaustiveness),
        "--scoring", scoring,
    ]

    logger.info("Running UniDock: %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=str(out_dir))

    if result.returncode != 0:
        logger.error("UniDock failed: %s", result.stderr)
        return [DockingResult(
            ligand_name=Path(p).stem,
            pdbqt_out="",
            score=float("inf"),
            success=False,
            error=f"UniDock failed: {result.stderr[-500:]}",
        ) for p in ligand_pdbqts]

    return _parse_unidock_results(ligand_pdbqts, out_dir)


def _ensure_receptor_pdbqt(receptor_path: str, out_dir: Path) -> Path:
    """Convert receptor to PDBQT if needed (using obabel)."""
    receptor_path = Path(receptor_path)
    if receptor_path.suffix.lower() == ".pdbqt":
        return receptor_path

    out_pdbqt = out_dir / (receptor_path.stem + ".pdbqt")
    if out_pdbqt.exists():
        return out_pdbqt

    # Use AutoDockTools or obabel to convert
    cmd = ["obabel", str(receptor_path), "-O", str(out_pdbqt), "-xr", "--partialcharge", "gasteiger"]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0 or not out_pdbqt.exists():
        # Try python-based PDBQT prep
        raise RuntimeError(f"Failed to convert receptor to PDBQT: {result.stderr}")
    return out_pdbqt


def _parse_unidock_results(ligand_pdbqts: List[str], out_dir: Path) -> List[DockingResult]:
    """Parse UniDock output PDBQT files for scores."""
    results = []
    for pdbqt_in in ligand_pdbqts:
        name = Path(pdbqt_in).stem
        # UniDock outputs to <out_dir>/<name>_out.pdbqt or similar
        out_candidates = [
            out_dir / f"{name}_out.pdbqt",
            out_dir / f"{name}.pdbqt",
            out_dir / f"{name}_docked.pdbqt",
        ]
        out_file = next((p for p in out_candidates if p.exists()), None)

        if out_file is None:
            results.append(DockingResult(name, "", float("inf"), [], False, "Output not found"))
            continue

        scores = _extract_scores_from_pdbqt(out_file)
        best = min(scores) if scores else float("inf")
        results.append(DockingResult(name, str(out_file), best, scores))
    return results


def _extract_scores_from_pdbqt(pdbqt_path: Path) -> List[float]:
    """Extract binding affinity scores from PDBQT remarks."""
    scores = []
    with open(pdbqt_path) as f:
        for line in f:
            if line.startswith("REMARK VINA RESULT"):
                parts = line.split()
                if len(parts) >= 4:
                    try:
                        scores.append(float(parts[3]))
                    except ValueError:
                        pass
    return scores
