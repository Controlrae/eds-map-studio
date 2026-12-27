"""Command line interface.

    python -m semeds inspect report.docx
    python -m semeds run report_1.docx report_2.docx --config config.yaml --out results
    python -m semeds run examples/synthetic --config examples/demo_config.yaml --out results
"""
from __future__ import annotations

import argparse
import sys

from .config import load_config
from .io import discover_samples, load_sample


def _overrides(args) -> dict:
    o: dict = {"acquisition": {}, "preprocess": {}, "input": {}}
    if args.kv is not None:
        o["acquisition"]["kv"] = args.kv
    if args.detector:
        o["acquisition"]["detector"] = args.detector
    if getattr(args, "preprocess", None):
        o["preprocess"]["method"] = args.preprocess
    if args.um_per_px is not None:
        o["input"]["um_per_px"] = args.um_per_px
    return o


def cmd_inspect(args) -> int:
    cfg = load_config(args.config, _overrides(args))
    for inp in args.inputs:
        for p in discover_samples(inp):
            s = load_sample(p, cfg)
            shape = next(iter(s.maps.values())).shape
            print(f"\n=== {s.name}  (Level {s.level}) ===")
            print(f"intensity : {s.intensity_kind}")
            print(f"maps      : {', '.join(s.maps)}  {shape[1]} x {shape[0]} px")
            print(f"pixel size: {s.um_per_px:.4f} um/px  ({s.meta.get('um_per_px_source')})")
            print(f"field     : {shape[1] * s.um_per_px:.1f} x {shape[0] * s.um_per_px:.1f} um")
            if s.electron is not None:
                print(f"electron  : {s.electron.shape[1]} x {s.electron.shape[0]} px, {s.electron_um_per_px:.4f} um/px")
            for f in s.meta.get("files", []):
                print(f"  - {f['file']}: {f.get('kind')} {f.get('size_px')} "
                      f"bit_depth={f.get('bit_depth', 'n/a')} scalebar_px={f.get('scalebar_px', 'n/a')}")
    return 0


def cmd_run(args) -> int:
    from .report import run_batch
    cfg = load_config(args.config, _overrides(args))
    out = run_batch(args.inputs, cfg, args.out)
    print(f"\nreport : {out['report']}\nmetrics: {out['outdir'] / 'metrics_tidy.csv'}")
    return 1 if out["errors"] else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="semeds", description="SEM-EDS elemental map spatial analysis")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("inspect", cmd_inspect), ("run", cmd_run)):
        p = sub.add_parser(name)
        p.add_argument("inputs", nargs="+", help=".docx report(s), sample folder(s), or a folder of samples")
        p.add_argument("--config", help="YAML config file")
        p.add_argument("--kv", type=float, help="accelerating voltage in kV")
        p.add_argument("--detector", choices=["SE", "BSE"], help="electron image detector")
        p.add_argument("--um-per-px", type=float, dest="um_per_px", help="override map pixel size")
        if name == "run":
            p.add_argument("--out", default="results", help="output folder")
            p.add_argument("--preprocess", choices=["none", "gaussian", "bin"])
        p.set_defaults(fn=fn)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
