#!/usr/bin/env python
"""Virtual screening pipeline: SMILES → 3D conformers → p2rank pocket detection → UniDock docking → ranked CSV."""

import argparse
import csv
import os
import subprocess
import sys
import tempfile
from pathlib import Path

# ---------------------------------------------------------------------------
# Tool paths (defaults – overridable via env vars)
# ---------------------------------------------------------------------------
P2RANK = os.environ.get("P2RANK", os.path.expanduser("~/tools/p2rank/p2rank_2.5.1/prank"))
UNIDOCK = os.environ.get("UNIDOCK", os.path.expanduser("~/miniforge3/envs/unidock/bin/unidock"))


# ---------------------------------------------------------------------------
# 1. Read SMILES file
# ---------------------------------------------------------------------------
def read_smiles(path: str) -> list[tuple[str, str]]:
    """Return list of (smiles, name) from a SMILES file (one per line, optional tab-separated name)."""
    compounds = []
    with open(path) as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(None, 1)
            smi = parts[0]
            name = parts[1] if len(parts) > 1 else f"compound_{i}"
            compounds.append((smi, name))
    return compounds


# ---------------------------------------------------------------------------
# 2. 3D conformer generation + docking prep
# ---------------------------------------------------------------------------
def generate_conformers(compounds: list[tuple[str, str]], out_dir: Path) -> list[Path]:
    """Generate 3D conformers with RDKit ETKDG, write PDBQT via Meeko."""
    from rdkit import Chem
    from rdkit.Chem import AllChem
    from meeko import MoleculePreparation, PDBQTWriterLegacy

    pdbqt_paths = []
    for smi, name in compounds:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            print(f"[WARN] Cannot parse SMILES: {smi} ({name}), skipping")
            continue
        mol = Chem.AddHs(mol)
        status = AllChem.EmbedMolecule(mol, AllChem.ETKDGv3())
        if status != 0:
            print(f"[WARN] Embedding failed for {name}, skipping")
            continue
        AllChem.MMFFOptimizeMolecule(mol, maxIters=200)

        preparator = MoleculePreparation()
        mol_setups = preparator.prepare(mol)
        for setup in mol_setups:
            pdbqt_string, is_ok, err = PDBQTWriterLegacy.write_string(setup)
            if is_ok:
                out_path = out_dir / f"{name}.pdbqt"
                out_path.write_text(pdbqt_string)
                pdbqt_paths.append(out_path)
            else:
                print(f"[WARN] Meeko prep failed for {name}: {err}")
    return pdbqt_paths


# ---------------------------------------------------------------------------
# 3. Pocket detection with p2rank
# ---------------------------------------------------------------------------
def detect_pocket(target_pdb: str, work_dir: Path, p2rank_bin: str = P2RANK) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Run p2rank on target PDB, return (center_xyz, size_xyz) for the top-ranked pocket."""
    p2rank_out = work_dir / "p2rank_output"
    cmd = [p2rank_bin, "predict", "-f", str(target_pdb), "-o", str(p2rank_out)]
    subprocess.run(cmd, check=True, capture_output=True, text=True)

    # Parse predictions CSV
    pdb_name = Path(target_pdb).stem
    pred_csv = p2rank_out / f"{pdb_name}.pdb_predictions.csv"
    if not pred_csv.exists():
        # p2rank may use the full filename
        pred_csv = p2rank_out / f"{Path(target_pdb).name}_predictions.csv"

    with open(pred_csv) as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if not rows:
        raise RuntimeError("p2rank found no pockets")

    top = rows[0]
    # p2rank CSV columns have leading spaces in headers
    def g(key):
        for k, v in top.items():
            if k.strip() == key:
                return float(v.strip())
        raise KeyError(f"Column {key!r} not found in p2rank output")

    cx, cy, cz = g("center_x"), g("center_y"), g("center_z")
    # Use a default box size of 22.5 Å per side (common for docking)
    size = (22.5, 22.5, 22.5)
    return (cx, cy, cz), size


# ---------------------------------------------------------------------------
# 4. UniDock batch docking
# ---------------------------------------------------------------------------
def run_docking(
    receptor_pdb: str,
    ligand_paths: list[Path],
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    out_dir: Path,
    unidock_bin: str = UNIDOCK,
) -> Path:
    """Run UniDock batch docking. Returns path to output directory."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # Write ligand index file
    index_file = out_dir / "ligand_index.txt"
    index_file.write_text("\n".join(str(p) for p in ligand_paths) + "\n")

    cmd = [
        unidock_bin,
        "--receptor", str(receptor_pdb),
        "--ligand_index", str(index_file),
        "--center_x", str(center[0]),
        "--center_y", str(center[1]),
        "--center_z", str(center[2]),
        "--size_x", str(size[0]),
        "--size_y", str(size[1]),
        "--size_z", str(size[2]),
        "--dir", str(out_dir),
        "--exhaustiveness", "8",
        "--num_modes", "1",
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return out_dir


# ---------------------------------------------------------------------------
# 5. Parse scores & rank
# ---------------------------------------------------------------------------
def parse_scores(dock_dir: Path, compounds: list[tuple[str, str]]) -> list[dict]:
    """Parse docking scores from UniDock PDBQT output files."""
    name_to_smi = {name: smi for smi, name in compounds}
    results = []
    for pdbqt_file in dock_dir.glob("*_out.pdbqt"):
        name = pdbqt_file.stem.replace("_out", "")
        score = None
        with open(pdbqt_file) as f:
            for line in f:
                if line.startswith("REMARK VINA RESULT:"):
                    parts = line.split()
                    score = float(parts[3])
                    break
        if score is not None and name in name_to_smi:
            results.append({"name": name, "smiles": name_to_smi[name], "score": score})

    results.sort(key=lambda x: x["score"])  # lower (more negative) = better
    for i, r in enumerate(results, 1):
        r["rank"] = i
    return results


# ---------------------------------------------------------------------------
# 6. Output results
# ---------------------------------------------------------------------------
def write_results(results: list[dict], out_dir: Path, top_n: int, dock_dir: Path):
    """Write ranked_compounds.csv and top10_poses.sdf."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # CSV
    csv_path = out_dir / "ranked_compounds.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["rank", "name", "smiles", "score"])
        writer.writeheader()
        writer.writerows(results)
    print(f"Wrote {csv_path} ({len(results)} compounds)")

    # Top poses SDF – convert top N PDBQT to SDF via RDKit
    from rdkit import Chem

    sdf_path = out_dir / "top10_poses.sdf"
    w = Chem.SDWriter(str(sdf_path))
    for r in results[:top_n]:
        pdbqt_file = dock_dir / f"{r['name']}_out.pdbqt"
        if not pdbqt_file.exists():
            continue
        # Read as PDB (PDBQT is mostly PDB-compatible for coordinate extraction)
        mol = Chem.MolFromPDBFile(str(pdbqt_file), sanitize=False, removeHs=False)
        if mol is not None:
            mol.SetProp("_Name", r["name"])
            mol.SetProp("docking_score", str(r["score"]))
            mol.SetProp("smiles", r["smiles"])
            w.write(mol)
    w.close()
    print(f"Wrote {sdf_path} (top {top_n} poses)")


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Virtual screening pipeline")
    parser.add_argument("--smiles", required=True, help="SMILES file (one per line, optional name column)")
    parser.add_argument("--target", required=True, help="Target protein PDB file")
    parser.add_argument("--output", default="screening_results/", help="Output directory")
    parser.add_argument("--top", type=int, default=10, help="Number of top poses to save")
    args = parser.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="vscreen_") as tmpdir:
        work_dir = Path(tmpdir)

        # Step 1: Read SMILES
        print("=== Step 1: Reading SMILES ===")
        compounds = read_smiles(args.smiles)
        print(f"  Loaded {len(compounds)} compounds")

        # Step 2: Generate 3D conformers + PDBQT
        print("=== Step 2: 3D conformer generation + docking prep ===")
        pdbqt_dir = work_dir / "ligands"
        pdbqt_dir.mkdir()
        pdbqt_paths = generate_conformers(compounds, pdbqt_dir)
        print(f"  Prepared {len(pdbqt_paths)} ligands")
        if not pdbqt_paths:
            print("ERROR: No ligands prepared, exiting.")
            sys.exit(1)

        # Step 3: Pocket detection
        print("=== Step 3: Pocket detection (p2rank) ===")
        center, size = detect_pocket(args.target, work_dir)
        print(f"  Pocket center: {center}")
        print(f"  Box size: {size}")

        # Step 4: Docking
        print("=== Step 4: UniDock batch docking ===")
        dock_dir = work_dir / "docking_output"
        run_docking(args.target, pdbqt_paths, center, size, dock_dir)
        print("  Docking complete")

        # Step 5: Parse & rank
        print("=== Step 5: Parsing scores ===")
        results = parse_scores(dock_dir, compounds)
        print(f"  Ranked {len(results)} compounds")

        # Step 6: Output
        print("=== Step 6: Writing results ===")
        write_results(results, out_dir, args.top, dock_dir)

    print("=== Done ===")


if __name__ == "__main__":
    main()
