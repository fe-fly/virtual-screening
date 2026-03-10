"""Tests for the virtual screening pipeline."""

import csv
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

from screen import read_smiles, parse_scores, write_results, detect_pocket, run_docking

# ---------------------------------------------------------------------------
# Toy SMILES data
# ---------------------------------------------------------------------------
TOY_SMILES = [
    ("C", "methane"),
    ("CC", "ethane"),
    ("CCO", "ethanol"),
    ("c1ccccc1", "benzene"),
    ("CC(=O)O", "acetic_acid"),
]


@pytest.fixture
def smiles_file(tmp_path):
    f = tmp_path / "compounds.smi"
    f.write_text("\n".join(f"{smi}\t{name}" for smi, name in TOY_SMILES) + "\n")
    return f


@pytest.fixture
def mock_results():
    return [
        {"name": "benzene", "smiles": "c1ccccc1", "score": -7.2},
        {"name": "ethanol", "smiles": "CCO", "score": -5.1},
        {"name": "acetic_acid", "smiles": "CC(=O)O", "score": -4.8},
        {"name": "ethane", "smiles": "CC", "score": -3.5},
        {"name": "methane", "smiles": "C", "score": -2.1},
    ]


# ---------------------------------------------------------------------------
# Test: read_smiles
# ---------------------------------------------------------------------------
def test_read_smiles(smiles_file):
    compounds = read_smiles(str(smiles_file))
    assert len(compounds) == 5
    assert compounds[0] == ("C", "methane")
    assert compounds[3] == ("c1ccccc1", "benzene")


def test_read_smiles_no_names(tmp_path):
    f = tmp_path / "nonames.smi"
    f.write_text("C\nCC\nCCO\n")
    compounds = read_smiles(str(f))
    assert len(compounds) == 3
    # Auto-generated names
    assert all(name.startswith("compound_") for _, name in compounds)


# ---------------------------------------------------------------------------
# Test: parse_scores
# ---------------------------------------------------------------------------
def test_parse_scores(tmp_path):
    # Create mock PDBQT output files
    for name, score in [("methane", -2.1), ("ethane", -3.5), ("benzene", -7.2)]:
        pdbqt = tmp_path / f"{name}_out.pdbqt"
        pdbqt.write_text(
            f"REMARK VINA RESULT:    {score}      0.000      0.000\n"
            "ATOM      1  C   LIG     1       0.000   0.000   0.000  1.00  0.00\n"
        )

    compounds = [("C", "methane"), ("CC", "ethane"), ("c1ccccc1", "benzene")]
    results = parse_scores(tmp_path, compounds)

    assert len(results) == 3
    # Should be sorted by score (most negative first)
    assert results[0]["name"] == "benzene"
    assert results[0]["score"] == -7.2
    assert results[0]["rank"] == 1
    assert results[-1]["name"] == "methane"
    assert results[-1]["rank"] == 3


# ---------------------------------------------------------------------------
# Test: write_results CSV output
# ---------------------------------------------------------------------------
def test_write_results_csv(tmp_path, mock_results):
    # Add ranks
    for i, r in enumerate(mock_results, 1):
        r["rank"] = i

    dock_dir = tmp_path / "dock"
    dock_dir.mkdir()
    out_dir = tmp_path / "output"

    write_results(mock_results, out_dir, top_n=3, dock_dir=dock_dir)

    csv_path = out_dir / "ranked_compounds.csv"
    assert csv_path.exists()

    with open(csv_path) as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    # Check correct columns
    assert set(reader.fieldnames) == {"rank", "name", "smiles", "score"}
    # Check all 5 compounds present
    assert len(rows) == 5
    # Check ranking order (rank 1 has best score)
    assert rows[0]["rank"] == "1"
    assert rows[0]["name"] == "benzene"
    assert float(rows[0]["score"]) == -7.2


# ---------------------------------------------------------------------------
# Test: mock pocket detection
# ---------------------------------------------------------------------------
def test_detect_pocket_mock(tmp_path):
    """Mock p2rank subprocess and verify pocket parsing."""
    pdb_file = tmp_path / "protein.pdb"
    pdb_file.write_text("ATOM      1  CA  ALA A   1       0.000   0.000   0.000\n")

    # Create mock p2rank output
    def mock_run(cmd, **kwargs):
        out_dir = Path(cmd[cmd.index("-o") + 1])
        out_dir.mkdir(parents=True, exist_ok=True)
        pred_csv = out_dir / "protein.pdb_predictions.csv"
        pred_csv.write_text(
            " name, rank, score, probability, sas_points, surf_atoms, "
            "center_x, center_y, center_z, residue_ids, surf_atom_ids\n"
            " pocket1, 1, 15.2, 0.92, 35, 28, 10.5, 20.3, 30.1, A_42 A_43, 1 2 3\n"
            " pocket2, 2, 8.1, 0.65, 20, 15, 5.0, 10.0, 15.0, A_10 A_11, 4 5 6\n"
        )
        return MagicMock(returncode=0)

    with patch("screen.subprocess.run", side_effect=mock_run):
        center, size = detect_pocket(str(pdb_file), tmp_path)

    assert center == (10.5, 20.3, 30.1)
    assert size == (22.5, 22.5, 22.5)


# ---------------------------------------------------------------------------
# Test: mock docking
# ---------------------------------------------------------------------------
def test_run_docking_mock(tmp_path):
    """Mock UniDock subprocess call."""
    receptor = tmp_path / "receptor.pdb"
    receptor.write_text("ATOM\n")
    ligands = [tmp_path / "lig1.pdbqt", tmp_path / "lig2.pdbqt"]
    for l in ligands:
        l.write_text("ATOM\n")
    out_dir = tmp_path / "dock_out"

    def mock_run(cmd, **kwargs):
        Path(cmd[cmd.index("--dir") + 1]).mkdir(parents=True, exist_ok=True)
        return MagicMock(returncode=0)

    with patch("screen.subprocess.run", side_effect=mock_run):
        result = run_docking(str(receptor), ligands, (10, 20, 30), (22.5, 22.5, 22.5), out_dir)

    assert result == out_dir
    assert (out_dir / "ligand_index.txt").exists()


# ---------------------------------------------------------------------------
# Integration-style test: full pipeline with mocks
# ---------------------------------------------------------------------------
def test_full_pipeline_mock(smiles_file, tmp_path):
    """End-to-end test with mocked external tools, verifying final CSV."""
    from unittest.mock import patch

    out_dir = tmp_path / "results"

    # Mock pocket detection
    mock_center = (10.0, 20.0, 30.0)
    mock_size = (22.5, 22.5, 22.5)

    # Mock docking: create fake output files
    def mock_docking(receptor, ligands, center, size, dock_dir, **kw):
        dock_dir.mkdir(parents=True, exist_ok=True)
        scores = {"methane": -2.1, "ethane": -3.5, "ethanol": -5.1, "benzene": -7.2, "acetic_acid": -4.8}
        for lig_path in ligands:
            name = lig_path.stem
            out_file = dock_dir / f"{name}_out.pdbqt"
            out_file.write_text(
                f"REMARK VINA RESULT:    {scores.get(name, -1.0)}      0.000      0.000\n"
                "ATOM      1  C   LIG     1       0.000   0.000   0.000  1.00  0.00\n"
            )
        return dock_dir

    with patch("screen.detect_pocket", return_value=(mock_center, mock_size)), \
         patch("screen.run_docking", side_effect=mock_docking):
        # Import and run main with mocked args
        from screen import read_smiles, generate_conformers, parse_scores, write_results

        compounds = read_smiles(str(smiles_file))
        pdbqt_dir = tmp_path / "ligands"
        pdbqt_dir.mkdir()
        pdbqt_paths = generate_conformers(compounds, pdbqt_dir)

        dock_dir = tmp_path / "dock"
        mock_docking(None, pdbqt_paths, mock_center, mock_size, dock_dir)

        results = parse_scores(dock_dir, compounds)
        write_results(results, out_dir, top_n=3, dock_dir=dock_dir)

    # Verify CSV
    csv_path = out_dir / "ranked_compounds.csv"
    assert csv_path.exists()

    with open(csv_path) as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    assert set(reader.fieldnames) == {"rank", "name", "smiles", "score"}
    assert len(rows) >= 3  # At least some compounds should succeed
    # Verify ranking: rank 1 should have the most negative score
    scores = [float(r["score"]) for r in rows]
    assert scores == sorted(scores)  # Ascending order (most negative first)
    assert rows[0]["rank"] == "1"
