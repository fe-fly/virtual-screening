# Virtual Screening Pipeline

End-to-end virtual screening: receptor PDB + SMILES library → p2rank pocket detection → Meeko ligand prep → UniDock GPU docking → ranked CSV + JSON report.

## Requirements

- p2rank (installed at `~/.local/bin/prank`)
- Meeko + RDKit (`conda activate unidock`)
- UniDock (`conda activate unidock`)
- OpenBabel (`conda activate openfe`)

## Quick Start

```bash
conda activate unidock
vs-screen receptor.pdb compounds.smi ./results --top-n 50
```

Or via Python:

```python
from vs_pipeline import run_pipeline

result = run_pipeline(
    receptor_pdb="receptor.pdb",
    smiles_input="compounds.smi",   # CSV: name,smiles
    out_dir="results/",
    top_pocket=1,
    box_size=30.0,
)
print(f"Top hit: {result.top_hit_name} ({result.top_hit_score:.2f} kcal/mol)")
print(f"Results: {result.csv_path}")
```

## SMILES File Format

CSV (preferred):
```
aspirin,CC(=O)Oc1ccccc1C(=O)O
ibuprofen,CC(C)Cc1ccc(cc1)C(C)C(=O)O
```

Or bare SMILES (one per line) — auto-named mol_1, mol_2, ...

## Pipeline Steps

1. **p2rank** — Pocket detection on receptor PDB
2. **Meeko** — SMILES → 3D conformer → PDBQT
3. **UniDock** — GPU-accelerated batch docking (vina scoring)
4. **Report** — Ranked CSV + JSON summary (top hits, scores, poses)

## Output

```
results/
├── pockets/         # p2rank pocket predictions
├── ligands/         # Prepared PDBQT files
├── docked/          # UniDock output poses
└── report/
    ├── results.csv  # Ranked compounds: name, SMILES, score
    └── summary.json # Top 10 hits + statistics
```
