#!/usr/bin/env python3
"""Run structural attribution analyses against the exported epoch-100 and archived attributions."""
import argparse
from importlib import import_module
from pathlib import Path

core = import_module("24_analyze_carboxyl_context")
chemistry = import_module("25_analyze_compounds_nucleotides")
pair = import_module("26_analyze_structural_pairs")


def compute(out):
    data = core.load()
    core.stage2(out, data)
    nucleotide = {i: regions for i,m in data[3].items() if (regions := chemistry.partition(m)) is not None}
    chemistry.stage1(out, data, nucleotide)
    chemistry.stage4(out, data, nucleotide)
    pair.stage3_and_5(out, data, nucleotide)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--compute-only", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.compute_only and args.report_only:
        parser.error("Choose at most one of --compute-only or --report-only")
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.report_only:
        compute(args.out)
    if not args.compute_only:
        import_module("28_write_attribution_report").report(args.out)
