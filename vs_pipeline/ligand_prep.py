"""Ligand preparation via Meeko: SMILES → PDBQT."""

import logging
import tempfile
from pathlib import Path
from typing import List, Tuple, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class PreparedLigand:
    name: str
    smiles: str
    pdbqt_path: str
    success: bool
    error: Optional[str] = None


def prepare_ligands(
    smiles_list: List[Tuple[str, str]],  # [(name, smiles), ...]
    out_dir: str,
) -> List[PreparedLigand]:
    """Prepare ligands from SMILES using Meeko/RDKit. Returns list of PreparedLigand."""
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
        import meeko
        from meeko import MoleculePreparation
    except ImportError as e:
        raise ImportError(f"RDKit and Meeko are required: {e}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = []
    for name, smiles in smiles_list:
        result = _prepare_single(name, smiles, out_dir)
        results.append(result)

    successes = sum(1 for r in results if r.success)
    logger.info("Prepared %d/%d ligands", successes, len(results))
    return results


def _prepare_single(name: str, smiles: str, out_dir: Path) -> PreparedLigand:
    """Prepare a single ligand from SMILES to PDBQT."""
    try:
        from rdkit import Chem
        from rdkit.Chem import AllChem
        from meeko import MoleculePreparation

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return PreparedLigand(name, smiles, "", False, "Invalid SMILES")

        mol = Chem.AddHs(mol)
        ret = AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
        if ret != 0:
            return PreparedLigand(name, smiles, "", False, "3D embedding failed")
        AllChem.MMFFOptimizeMolecule(mol)

        preparator = MoleculePreparation()
        mol_setups = preparator.prepare(mol)
        if not mol_setups:
            return PreparedLigand(name, smiles, "", False, "Meeko preparation returned no setups")

        pdbqt_path = out_dir / f"{name}.pdbqt"
        from meeko import PDBQTWriterLegacy
        pdbqt_str, is_ok, err_msg = PDBQTWriterLegacy.write_string(mol_setups[0])
        if not is_ok:
            return PreparedLigand(name, smiles, "", False, f"PDBQT write error: {err_msg}")

        pdbqt_path.write_text(pdbqt_str)
        return PreparedLigand(name, smiles, str(pdbqt_path), True)

    except Exception as e:
        return PreparedLigand(name, smiles, "", False, str(e))


def read_smiles_file(smiles_file: str) -> List[Tuple[str, str]]:
    """Read SMILES from a file. Supports CSV (name,smiles), TSV, or bare SMILES."""
    path = Path(smiles_file)
    results = []
    with open(path) as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            # Try comma or tab separated
            if "," in line:
                parts = line.split(",", 1)
                if len(parts) == 2:
                    results.append((parts[0].strip(), parts[1].strip()))
                else:
                    results.append((f"mol_{i+1}", parts[0].strip()))
            elif "\t" in line:
                parts = line.split("\t", 1)
                if len(parts) == 2:
                    results.append((parts[0].strip(), parts[1].strip()))
                else:
                    results.append((f"mol_{i+1}", parts[0].strip()))
            else:
                results.append((f"mol_{i+1}", line))
    return results
