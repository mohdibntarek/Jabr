#!/usr/bin/env python3
"""Combine sparse factorization benchmark TSVs into markdown and TSV tables.

Usage:
  python3 benchmark/sparse_factorizations/summarize.py \
      benchmark/sparse_factorizations/results/<machine>
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path


def read_tsv(path: Path):
    if not path.is_file():
        return {}
    lines = [
        line
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    if not lines:
        return {}
    reader = csv.DictReader(lines, delimiter="\t")
    out = {}
    for row in reader:
        label = row.get("label", "").strip()
        factor = row.get("factor", "").strip()
        if not label or not factor:
            continue
        status = (row.get("status") or "").strip()
        ok = status.lower().startswith("ok")
        ms = row.get("ms") or row.get("factor_ms") or "NaN"
        try:
            value = float(ms)
        except ValueError:
            value = float("nan")
        if not ok or not math.isfinite(value):
            continue
        out[(label, factor)] = {
            "ms": value,
            "resid": float(row.get("resid", "nan") or "nan"),
            "method": row.get("method", ""),
        }
    return out


def fmt(ms):
    if ms is None or not math.isfinite(ms):
        return "—"
    if ms >= 100:
        return f"{ms:.1f}"
    if ms >= 10:
        return f"{ms:.2f}"
    if ms >= 1:
        return f"{ms:.3f}"
    return f"{ms:.4f}"


def geomean(values):
    values = [v for v in values if v > 0 and math.isfinite(v)]
    if not values:
        return float("nan")
    return math.exp(sum(math.log(v) for v in values) / len(values))


def main():
    results = Path(
        sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "results"
    )
    cases_path = results.parent / "cases.tsv"
    sym_cases_path = results.parent / "cases_symmetric.tsv"

    engines = {
        "julia": read_tsv(results / "julia_auto.tsv"),
        "zig": read_tsv(results / "zig_auto.tsv"),
        "suitesparse": read_tsv(results / "suitesparse.tsv"),
        "mumps": read_tsv(results / "mumps.tsv"),
        "eigen": read_tsv(results / "eigen.tsv"),
        "faer": read_tsv(results / "faer.tsv"),
        "smf": read_tsv(results / "smf.tsv"),
    }
    ext_names = ["suitesparse", "mumps", "eigen", "faer", "smf"]

    cases = []
    with open(cases_path, encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row.get("label"):
                cases.append((row["label"], row["factor"]))

    lines = []
    lines.append("# Sparse factorization benchmark summary")
    lines.append("")
    lines.append(
        "Single-thread median factorization time in milliseconds (lower is better). "
        "All solve residuals were checked; unsupported/error entries are shown as —. "
        "SuiteSparse = CHOLMOD/UMFPACK/SPQR; MUMPS = sequential MUMPS 5.9.2; "
        "Eigen = Eigen 3.4 sparse module; faer = faer 0.24.4; SMF = smf 0.3.4. "
        "For `conv2d` Cholesky/LDLT, the matrix is non-symmetric and symmetric-only "
        "factorizations use one triangle (the residual is not small); those rows are "
        "excluded from the ratio statistics."
    )
    lines.append("")
    lines.append(
        "| case | factor | Jabr Julia | Jabr Zig | SuiteSparse | MUMPS | Eigen | faer | SMF |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for label, factor in cases:
        row = [label, factor]
        for name in ["julia", "zig"] + ext_names:
            rec = engines[name].get((label, factor))
            row.append(fmt(rec["ms"] if rec else None))
        lines.append("| " + " | ".join(row) + " |")

    valid_cases = [
        (label, factor)
        for label, factor in cases
        if not (label.startswith("conv2d") and factor in ("chol", "ldlt"))
    ]
    lines.append("")
    lines.append("## Head-to-head ratios and wins")
    lines.append("")
    lines.append(
        "| engine | valid cases | faster than best external | median time / best external | geomean time / best external |"
    )
    lines.append("|---|---:|---:|---:|---:|")
    for ours in ("julia", "zig"):
        ratios = []
        wins = 0
        for key in valid_cases:
            rec = engines[ours].get(key)
            if rec is None:
                continue
            ext_ms = [
                engines[name][key]["ms"] for name in ext_names if key in engines[name]
            ]
            if not ext_ms:
                continue
            best = min(ext_ms)
            ratio = rec["ms"] / best
            ratios.append(ratio)
            wins += ratio <= 1.0
        if ratios:
            ratios_sorted = sorted(ratios)
            med = (
                ratios_sorted[len(ratios_sorted) // 2]
                if len(ratios_sorted) % 2
                else 0.5
                * (
                    ratios_sorted[len(ratios_sorted) // 2 - 1]
                    + ratios_sorted[len(ratios_sorted) // 2]
                )
            )
            lines.append(
                f"| Jabr {ours.capitalize()} | {len(ratios)} | {wins}/{len(ratios)} | "
                f"{med:.3f}x | {geomean(ratios):.3f}x |"
            )
    lines.append("")
    lines.append("Per-engine wins (Jabr Zig faster than that engine on valid cases):")
    lines.append("")
    lines.append("| external engine | Zig faster | median Zig / engine |")
    lines.append("|---|---:|---:|")
    for name in ext_names:
        ratios = []
        for key in valid_cases:
            ours = engines["zig"].get(key)
            ext = engines[name].get(key)
            if ours is not None and ext is not None:
                ratios.append(ours["ms"] / ext["ms"])
        if ratios:
            ratios_sorted = sorted(ratios)
            med = (
                ratios_sorted[len(ratios_sorted) // 2]
                if len(ratios_sorted) % 2
                else 0.5
                * (
                    ratios_sorted[len(ratios_sorted) // 2 - 1]
                    + ratios_sorted[len(ratios_sorted) // 2]
                )
            )
            wins = sum(r <= 1.0 for r in ratios)
            lines.append(f"| {name} | {wins}/{len(ratios)} | {med:.3f}x |")

    # Symmetric SMF suite (includes dense indefinite and small grids).
    sym_julia = read_tsv(results / "julia_symmetric.tsv")
    sym_zig = read_tsv(results / "zig_symmetric.tsv")
    sym_smf = read_tsv(results / "smf_symmetric.tsv")
    if sym_julia or sym_zig or sym_smf:
        lines.append("")
        lines.append("## Symmetric Cholesky/LDLT suite (SMF comparison)")
        lines.append("")
        lines.append("| case | factor | Jabr Julia | Jabr Zig | SMF |")
        lines.append("|---|---|---:|---:|---:|")
        with open(sym_cases_path, encoding="utf-8") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                if not row.get("label"):
                    continue
                key = (row["label"], row["factor"])
                vals = [
                    fmt(sym_julia[key]["ms"]) if key in sym_julia else "—",
                    fmt(sym_zig[key]["ms"]) if key in sym_zig else "—",
                    fmt(sym_smf[key]["ms"]) if key in sym_smf else "—",
                ]
                lines.append(f"| {key[0]} | {key[1]} | " + " | ".join(vals) + " |")

    # Residual audit.
    lines.append("")
    lines.append("## Residual audit")
    lines.append("")
    lines.append(
        "Validated residuals (square and wide solves: ||A x - b|| / ||b||; "
        "tall QR: least-squares residual)."
    )
    lines.append("")
    lines.append("| engine | ok rows | max residual (non-conv2d symmetric factor) |")
    lines.append("|---|---:|---:|")
    for name, table in engines.items():
        vals = []
        for (label, factor), rec in table.items():
            if label.startswith("conv2d") and factor in ("chol", "ldlt"):
                continue
            vals.append(rec["resid"])
        if vals:
            lines.append(f"| {name} | {len(table)} | {max(vals):.3e} |")

    out_md = results / "summary.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"WROTE {out_md}")


if __name__ == "__main__":
    main()
