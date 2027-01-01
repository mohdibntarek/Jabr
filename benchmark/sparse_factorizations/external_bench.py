#!/usr/bin/env python3
"""Run the external faer or Eigen sparse factorization benchmark binaries.

The binaries expose a small black-box CLI:
  <binary> --family=lap2d --N=60 --factor=chol --threads=1 --reps=2 --samples=5
and print one TSV-like result line per factorization.

Environment:
  FAER_BENCH    Path to the faer sparse benchmark binary.
  EIGEN_BENCH   Path to the Eigen sparse benchmark binary.

Usage:
  python3 benchmark/sparse_factorizations/external_bench.py \
      --engine=faer --cases=benchmark/sparse_factorizations/cases.tsv \
      --out=benchmark/sparse_factorizations/results/<machine>/faer.tsv
"""

from __future__ import annotations

import csv
import os
import subprocess
import sys
import time
from pathlib import Path


def parse_opts():
    opts = {
        "engine": "faer",
        "cases": str(Path(__file__).parent / "cases.tsv"),
        "out": "",
        "reps": "2",
        "samples": "5",
        "timeout": "180",
    }
    args = sys.argv[1:]
    i = 0
    while i < len(args):
        arg = args[i]
        if not arg.startswith("--"):
            raise SystemExit(f"unexpected argument: {arg}")
        if "=" in arg:
            key, value = arg[2:].split("=", 1)
        else:
            key = arg[2:]
            i += 1
            if i >= len(args):
                raise SystemExit(f"missing value for --{key}")
            value = args[i]
        if key not in opts:
            raise SystemExit(f"unknown option --{key}")
        opts[key] = value
        i += 1
    if opts["engine"] not in ("faer", "eigen"):
        raise SystemExit("--engine must be faer or eigen")
    return opts


def read_cases(path):
    with open(path, encoding="utf-8") as f:
        return [row for row in csv.DictReader(f, delimiter="\t") if row.get("label")]


def run_case(engine, binary, case, opts):
    label = case["label"]
    family = case["family"]
    n = case["N"]
    factor = case["factor"]
    timeout = float(opts["timeout"])
    if (
        engine == "eigen"
        and factor == "qr"
        and ((family == "lap2d" and int(n) >= 60) or family == "conv2d")
    ):
        return [
            (
                engine,
                label,
                family,
                n,
                factor,
                "sparse_qr",
                "1",
                "NaN",
                "NaN",
                "SKIP: Eigen SparseQR too slow on this case",
            )
        ]
    cmd = [
        binary,
        f"--family={family}",
        f"--N={n}",
        f"--factor={factor}",
        "--threads=1",
        f"--reps={opts['reps']}",
        f"--samples={opts['samples']}",
    ]
    env = os.environ.copy()
    for var in (
        "JULIA_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "RAYON_NUM_THREADS",
    ):
        env[var] = "1"
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, env=env
        )
        text = (proc.stdout or "") + "\n" + (proc.stderr or "")
    except subprocess.TimeoutExpired:
        return [
            (
                engine,
                label,
                family,
                n,
                factor,
                "error",
                "1",
                "NaN",
                "NaN",
                "ERROR: timeout",
            )
        ]
    rows = []
    for line in text.splitlines():
        if not line.startswith(engine + "\t"):
            continue
        parts = line.split("\t")
        if len(parts) >= 4 and parts[3] != "ERROR":
            method = parts[2]
            try:
                ms = float(parts[3])
            except ValueError:
                ms = float("nan")
            resid = float("nan")
            if len(parts) >= 6 and parts[5].startswith("resid="):
                try:
                    resid = float(parts[5].split("=", 1)[1])
                except ValueError:
                    pass
            rows.append(
                (
                    engine,
                    label,
                    family,
                    n,
                    factor,
                    method,
                    "1",
                    str(ms),
                    str(resid),
                    "ok",
                )
            )
        else:
            method = parts[2] if len(parts) > 2 else "error"
            message = " ".join(parts[4:]) if len(parts) > 4 else "factorization error"
            rows.append(
                (
                    engine,
                    label,
                    family,
                    n,
                    factor,
                    method,
                    "1",
                    "NaN",
                    "NaN",
                    "ERROR: " + message,
                )
            )
    if not rows:
        tail = text.strip()[-200:].replace("\n", " ")
        rows.append(
            (
                engine,
                label,
                family,
                n,
                factor,
                "error",
                "1",
                "NaN",
                "NaN",
                f"ERROR: no output (exit {proc.returncode}): {tail}",
            )
        )
    return rows


def main():
    opts = parse_opts()
    engine = opts["engine"]
    env_name = "FAER_BENCH" if engine == "faer" else "EIGEN_BENCH"
    binary = os.environ.get(env_name, "")
    if not binary or not Path(binary).is_file():
        raise SystemExit(f"set {env_name} to the compiled {engine} benchmark binary")
    cases = read_cases(opts["cases"])
    out_path = opts["out"]
    out = (
        sys.stdout
        if not out_path
        else open(out_path, "w", newline="", encoding="utf-8")
    )
    try:
        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        writer.writerow(
            [
                "engine",
                "label",
                "family",
                "N",
                "factor",
                "method",
                "threads",
                "ms",
                "resid",
                "status",
            ]
        )
        out.flush()
        for case in cases:
            started = time.perf_counter()
            for row in run_case(engine, binary, case, opts):
                writer.writerow(row)
                out.flush()
            elapsed = time.perf_counter() - started
            if elapsed > 60:
                print(
                    f"{case['label']} {case['factor']} took {elapsed:.1f}s",
                    file=sys.stderr,
                )
    finally:
        if out_path:
            out.close()


if __name__ == "__main__":
    main()
