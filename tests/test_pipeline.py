"""Tests for the virtual screening pipeline (mocked dependencies)."""

import json
import csv
import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock


# ─── Pocket Detection ───────────────────────────────────────────────────────


def test_pocket_parsing(tmp_path):
    """Test p2rank CSV parsing."""
    csv_content = """\
  rank,   name, residue_ids,   score, probability,    center_x,    center_y,    center_z, surf_atoms,  surf_atom_ids\n   1, pocket1,  A_10_...,  32.45,      0.921,       12.34,      -5.67,       8.90,        15,  A_10 A_11\n   2, pocket2,  A_20_...,  18.23,      0.712,       -2.11,      14.50,      -3.25,        9,  A_20\n"""
    pred_csv = tmp_path / "receptor_predictions.csv"
    pred_csv.write_text(csv_content)

    from vs_pipeline.pocket import _parse_p2rank_csv
    pockets = _parse_p2rank_csv(pred_csv)
    assert len(pockets) == 2
    assert pockets[0].rank == 1
    assert abs(pockets[0].score - 32.45) < 0.01
    assert abs(pockets[0].center_x - 12.34) < 0.01


def test_detect_pockets_calls_prank(tmp_path):
    """Test detect_pockets calls p2rank and parses results."""
    from vs_pipeline.pocket import Pocket

    mock_pocket = Pocket(rank=1, score=32.0, probability=0.9,
                         center_x=1.0, center_y=2.0, center_z=3.0)

    with patch("vs_pipeline.pocket.subprocess.run") as mock_run, \
         patch("vs_pipeline.pocket._parse_p2rank_csv", return_value=[mock_pocket]):
        mock_run.return_value = MagicMock(returncode=0)
        receptor = tmp_path / "receptor.pdb"
        receptor.write_text("ATOM  1  CA  GLY A   1")

        from vs_pipeline.pocket import detect_pockets
        pockets = detect_pockets(str(receptor), str(tmp_path / "pockets"), top_n=1)
        assert len(pockets) == 1
        assert pockets[0].center_x == 1.0


# ─── Ligand Preparation ─────────────────────────────────────────────────────


def test_read_smiles_file_csv(tmp_path):
    """Test reading CSV SMILES file."""
    smi_file = tmp_path / "compounds.smi"
    smi_file.write_text("aspirin,CC(=O)Oc1ccccc1C(=O)O\nibuprofen,CC(C)Cc1ccc(cc1)C(C)C(=O)O\n")

    from vs_pipeline.ligand_prep import read_smiles_file
    result = read_smiles_file(str(smi_file))
    assert len(result) == 2
    assert result[0] == ("aspirin", "CC(=O)Oc1ccccc1C(=O)O")
    assert result[1][0] == "ibuprofen"


def test_read_smiles_file_bare(tmp_path):
    """Test reading bare SMILES file."""
    smi_file = tmp_path / "bare.smi"
    smi_file.write_text("CC(=O)Oc1ccccc1C(=O)O\nCC(C)Cc1ccc(cc1)C(C)C(=O)O\n")

    from vs_pipeline.ligand_prep import read_smiles_file
    result = read_smiles_file(str(smi_file))
    assert len(result) == 2
    assert result[0][0] == "mol_1"
    assert result[1][0] == "mol_2"


def test_prepare_ligands_mocked(tmp_path):
    """Test ligand preparation with mocked Meeko."""
    from vs_pipeline.ligand_prep import PreparedLigand

    mock_result = PreparedLigand("aspirin", "CC(=O)Oc1ccccc1C(=O)O",
                                 str(tmp_path / "aspirin.pdbqt"), True)

    with patch("vs_pipeline.ligand_prep._prepare_single", return_value=mock_result):
        from vs_pipeline.ligand_prep import prepare_ligands
        results = prepare_ligands([("aspirin", "CC(=O)Oc1ccccc1C(=O)O")], str(tmp_path))
        assert len(results) == 1
        assert results[0].success is True
        assert results[0].name == "aspirin"


# ─── Docking ────────────────────────────────────────────────────────────────


def test_extract_scores_from_pdbqt(tmp_path):
    """Test score extraction from UniDock PDBQT output."""
    pdbqt = tmp_path / "mol_out.pdbqt"
    pdbqt.write_text("""\
REMARK VINA RESULT:  -8.234      0.000      0.000
REMARK VINA RESULT:  -7.100      1.200      2.300
MODEL 1
ATOM  ...
ENDMDL
""")
    from vs_pipeline.docking import _extract_scores_from_pdbqt
    scores = _extract_scores_from_pdbqt(pdbqt)
    assert len(scores) == 2
    assert abs(scores[0] - (-8.234)) < 0.001


def test_run_unidock_mocked(tmp_path):
    """Test UniDock runner with mocked subprocess."""
    from vs_pipeline.docking import DockingResult

    mock_results = [
        DockingResult("mol_1", str(tmp_path / "mol_1_out.pdbqt"), -8.5, [-8.5, -7.8]),
    ]

    with patch("vs_pipeline.docking.subprocess.run") as mock_run, \
         patch("vs_pipeline.docking._parse_unidock_results", return_value=mock_results):
        mock_run.return_value = MagicMock(returncode=0)
        pdbqt_file = tmp_path / "mol_1.pdbqt"
        pdbqt_file.write_text("REMARK mock")
        receptor = tmp_path / "receptor.pdbqt"
        receptor.write_text("REMARK mock receptor")

        from vs_pipeline.docking import run_unidock
        results = run_unidock(
            receptor_pdbqt=str(receptor),
            ligand_pdbqts=[str(pdbqt_file)],
            out_dir=str(tmp_path / "docked"),
            center_x=0.0, center_y=0.0, center_z=0.0,
        )
        assert len(results) == 1
        assert results[0].score == -8.5


# ─── Report ─────────────────────────────────────────────────────────────────


def test_generate_report(tmp_path):
    """Test report generation: CSV + JSON."""
    from vs_pipeline.docking import DockingResult
    from vs_pipeline.report import generate_report

    results = [
        DockingResult("mol_a", str(tmp_path / "mol_a_out.pdbqt"), -9.1, [-9.1, -8.2]),
        DockingResult("mol_b", str(tmp_path / "mol_b_out.pdbqt"), -7.5, [-7.5]),
        DockingResult("mol_c", "", float("inf"), [], False, "Prep failed"),
    ]
    smiles_map = {"mol_a": "CC", "mol_b": "CN", "mol_c": "CO"}

    csv_path = generate_report(results, smiles_map, str(tmp_path / "report"))

    # Check CSV
    with open(csv_path) as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["Rank", "Name", "SMILES", "Score (kcal/mol)", "Pose File"]
    assert rows[1][1] == "mol_a"  # Best score first
    assert float(rows[1][3]) < float(rows[2][3])  # Sorted ascending

    # Check JSON
    with open(tmp_path / "report" / "summary.json") as f:
        summary = json.load(f)
    assert summary["top_hit"]["name"] == "mol_a"
    assert summary["successful"] == 2  # mol_c failed


# ─── End-to-End Pipeline ─────────────────────────────────────────────────────


def test_run_pipeline_mocked(tmp_path):
    """Test full pipeline with all dependencies mocked."""
    from vs_pipeline.pocket import Pocket
    from vs_pipeline.ligand_prep import PreparedLigand
    from vs_pipeline.docking import DockingResult

    mock_pocket = Pocket(1, 30.0, 0.9, 10.0, 20.0, 30.0)
    mock_ligand = PreparedLigand("aspirin", "CC(=O)Oc1ccccc1C(=O)O",
                                 str(tmp_path / "aspirin.pdbqt"), True)
    mock_dock = DockingResult("aspirin", str(tmp_path / "aspirin_out.pdbqt"), -8.7, [-8.7])

    receptor = tmp_path / "receptor.pdb"
    receptor.write_text("ATOM  1  CA  GLY A   1\n")
    smi_file = tmp_path / "compounds.smi"
    smi_file.write_text("aspirin,CC(=O)Oc1ccccc1C(=O)O\n")

    with patch("vs_pipeline.pipeline.detect_pockets", return_value=[mock_pocket]), \
         patch("vs_pipeline.pipeline.prepare_ligands", return_value=[mock_ligand]), \
         patch("vs_pipeline.pipeline.run_unidock", return_value=[mock_dock]):

        from vs_pipeline.pipeline import run_pipeline
        result = run_pipeline(
            receptor_pdb=str(receptor),
            smiles_input=str(smi_file),
            out_dir=str(tmp_path / "out"),
        )

    assert result.n_docked == 1
    assert result.n_successful == 1
    assert result.top_hit_name == "aspirin"
    assert result.top_hit_score == -8.7
    assert Path(result.csv_path).exists()
