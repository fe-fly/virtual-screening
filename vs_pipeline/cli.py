"""CLI for virtual screening pipeline."""

import argparse
import logging
import json
import sys
from pathlib import Path

from . import run_pipeline


def main():
    parser = argparse.ArgumentParser(
        description="Virtual Screening: receptor PDB + SMILES → ranked docking results"
    )
    parser.add_argument("receptor", help="Receptor PDB file")
    parser.add_argument("smiles", help="SMILES file (CSV: name,smiles or bare SMILES)")
    parser.add_argument("out_dir", help="Output directory")
    parser.add_argument("--pocket", type=int, default=1,
                        help="Use Nth pocket from p2rank (default: 1)")
    parser.add_argument("--box-size", type=float, default=30.0,
                        help="Docking box size in Å (default: 30)")
    parser.add_argument("--num-modes", type=int, default=9,
                        help="Docking poses per ligand (default: 9)")
    parser.add_argument("--exhaustiveness", type=int, default=512,
                        help="UniDock exhaustiveness (default: 512)")
    parser.add_argument("--scoring", choices=["vina", "vinardo", "ad4"], default="vina",
                        help="Scoring function (default: vina)")
    parser.add_argument("--top-n", type=int, default=None,
                        help="Report top N hits only")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="Verbose logging")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    result = run_pipeline(
        receptor_pdb=args.receptor,
        smiles_input=args.smiles,
        out_dir=args.out_dir,
        top_pocket=args.pocket,
        box_size=args.box_size,
        num_modes=args.num_modes,
        exhaustiveness=args.exhaustiveness,
        scoring=args.scoring,
        top_n_report=args.top_n,
    )

    print(f"\n✅ Virtual Screening Complete")
    print(f"   Docked:     {result.n_successful}/{result.n_docked} ligands")
    if result.top_hit_name:
        print(f"   Top hit:    {result.top_hit_name} ({result.top_hit_score:.3f} kcal/mol)")
    print(f"   Results:    {result.csv_path}")
    print(f"   Summary:    {result.summary_path}")


if __name__ == "__main__":
    main()
