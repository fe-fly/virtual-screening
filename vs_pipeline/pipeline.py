"""Virtual Screening Pipeline orchestrator."""

import logging
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

from .pocket import detect_pockets, Pocket
from .ligand_prep import prepare_ligands, PreparedLigand, read_smiles_file
from .docking import run_unidock, DockingResult
from .report import generate_report

logger = logging.getLogger(__name__)


@dataclass
class VirtualScreeningResult:
    csv_path: str
    summary_path: str
    n_docked: int
    n_successful: int
    top_hit_name: Optional[str]
    top_hit_score: Optional[float]
    pocket: Optional[Pocket] = None
    all_results: List[DockingResult] = field(default_factory=list)


def run_pipeline(
    receptor_pdb: str,
    smiles_input,  # str (file path) or List[(name, smiles)]
    out_dir: str,
    top_pocket: int = 1,
    box_size: float = 30.0,
    num_modes: int = 9,
    exhaustiveness: int = 512,
    scoring: str = "vina",
    top_n_report: Optional[int] = None,
) -> VirtualScreeningResult:
    """
    Run end-to-end virtual screening:
    1. p2rank pocket detection
    2. Meeko ligand prep (SMILES → PDBQT)
    3. UniDock GPU docking
    4. Ranked CSV + JSON report

    Args:
        receptor_pdb: Path to receptor PDB file
        smiles_input: Path to SMILES file (CSV/TSV) or list of (name, smiles) tuples
        out_dir: Output directory
        top_pocket: Use Nth ranked pocket (1-indexed)
        box_size: Docking box size in Å (applied to x, y, z)
        num_modes: Number of docking poses per ligand
        exhaustiveness: UniDock exhaustiveness
        scoring: UniDock scoring function (vina, vinardo, ad4)
        top_n_report: Only include top N hits in report (None = all)
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Pocket detection
    logger.info("Step 1: Detecting pockets with p2rank...")
    pocket_dir = out_dir / "pockets"
    pockets = detect_pockets(receptor_pdb, str(pocket_dir), top_n=top_pocket)
    if not pockets:
        raise RuntimeError("p2rank found no pockets in receptor")
    pocket = pockets[0]
    logger.info("Using pocket: center=(%.2f, %.2f, %.2f) score=%.3f",
                pocket.center_x, pocket.center_y, pocket.center_z, pocket.score)

    # Step 2: Load and prepare ligands
    if isinstance(smiles_input, str):
        smiles_list = read_smiles_file(smiles_input)
    else:
        smiles_list = smiles_input

    logger.info("Step 2: Preparing %d ligands with Meeko...", len(smiles_list))
    ligand_dir = out_dir / "ligands"
    prepared = prepare_ligands(smiles_list, str(ligand_dir))

    successful_pdbqts = [p.pdbqt_path for p in prepared if p.success]
    failed = [p for p in prepared if not p.success]
    if failed:
        logger.warning("%d ligands failed prep: %s", len(failed),
                      [f"{p.name}: {p.error}" for p in failed[:5]])
    if not successful_pdbqts:
        raise RuntimeError("No ligands successfully prepared")

    # Step 3: UniDock docking
    logger.info("Step 3: Docking %d ligands with UniDock...", len(successful_pdbqts))
    dock_dir = out_dir / "docked"
    docking_results = run_unidock(
        receptor_pdbqt=receptor_pdb,
        ligand_pdbqts=successful_pdbqts,
        out_dir=str(dock_dir),
        center_x=pocket.center_x,
        center_y=pocket.center_y,
        center_z=pocket.center_z,
        size_x=box_size,
        size_y=box_size,
        size_z=box_size,
        num_modes=num_modes,
        exhaustiveness=exhaustiveness,
        scoring=scoring,
    )

    # Step 4: Report
    logger.info("Step 4: Generating report...")
    smiles_map = {name: smi for name, smi in smiles_list}
    report_dir = out_dir / "report"
    csv_path = generate_report(docking_results, smiles_map, str(report_dir), top_n=top_n_report)

    # Summary
    successful = [r for r in docking_results if r.success]
    top = min(successful, key=lambda r: r.score) if successful else None

    return VirtualScreeningResult(
        csv_path=csv_path,
        summary_path=str(report_dir / "summary.json"),
        n_docked=len(docking_results),
        n_successful=len(successful),
        top_hit_name=top.ligand_name if top else None,
        top_hit_score=top.score if top else None,
        pocket=pocket,
        all_results=docking_results,
    )
