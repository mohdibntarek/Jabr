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
        try:
            threads = int((row.get("threads") or "1").strip() or "1")
        except ValueError:
            threads = 1
        out[(label, factor, threads)] = {
            "ms": value,
            "resid": float(row.get("resid", "nan") or "nan"),
            "method": row.get("method", ""),
        }
    return out


def fmt(ms):
    if ms is None or not math.isfinite(ms):
        return "\u2014"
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


def median(values):
    ordered = sorted(values)
    n = len(ordered)
    if n % 2:
        return ordered[n // 2]
    return 0.5 * (ordered[n // 2 - 1] + ordered[n // 2])


def read_case_list(path: Path):
    cases = []
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row.get("label"):
                cases.append((row["label"], row["factor"]))
    return cases


def main():
    base = Path(__file__).resolve().parent
    results = Path(sys.argv[1]) if len(sys.argv) > 1 else base / "results"
    cases_path = base / "cases.tsv"
    sym_cases_path = base / "cases_symmetric.tsv"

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
    cases = read_case_list(cases_path)
    all_threads = sorted({key[2] for table in engines.values() for key in table})
    if not all_threads:
        all_threads = [1]

    lines = []
    lines.append("# Sparse factorization benchmark summary")
    lines.append("")
    lines.append(
        "Median factorization time in milliseconds (lower is better) by thread count. "
        "All solve residuals were checked; unsupported/error entries are shown as \u2014. "
        "Engines with only a single-threaded path are recorded at 1 thread and shown "
        "as \u2014 elsewhere. SuiteSparse = CHOLMOD/UMFPACK/SPQR; MUMPS = sequential MUMPS 5.9.2; "
        "Eigen = Eigen 3.4 sparse module; faer = faer 0.24.4; SMF = smf 0.3.4. "
        "For `conv2d` Cholesky/LDLT, the matrix is non-symmetric and symmetric-only "
        "factorizations use one triangle (the residual is not small); those rows are "
        "excluded from the ratio statistics."
    )
    lines.append("")

    valid_cases = [
        (label, factor)
        for label, factor in cases
        if not (label.startswith("conv2d") and factor in ("chol", "ldlt"))
    ]

    for th in all_threads:
        suffix = "s" if th != 1 else ""
        lines.append(f"## {th} thread{suffix}")
        lines.append("")
        lines.append(
            "| case | factor | Jabr Julia | Jabr Zig | SuiteSparse | MUMPS | Eigen | faer | SMF |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for label, factor in cases:
            row = [label, factor]
            for name in ["julia", "zig"] + ext_names:
                rec = engines[name].get((label, factor, th))
                row.append(fmt(rec["ms"] if rec else None))
            lines.append("| " + " | ".join(row) + " |")

        lines.append("")
        lines.append(f"### Head-to-head ratios and wins ({th} thread{suffix})")
        lines.append("")
        lines.append(
            "| engine | valid cases | faster than best external | median time / best external | geomean time / best external |"
        )
        lines.append("|---|---:|---:|---:|---:|")
        any_ratio = False
        for ours in ("julia", "zig"):
            ratios = []
            wins = 0
            for label, factor in valid_cases:
                rec = engines[ours].get((label, factor, th))
                if rec is None:
                    continue
                ext_ms = [
                    engines[name][(label, factor, th)]["ms"]
                    for name in ext_names
                    if (label, factor, th) in engines[name]
                ]
                if not ext_ms:
                    continue
                best = min(ext_ms)
                ratio = rec["ms"] / best
                ratios.append(ratio)
                wins += ratio <= 1.0
            if ratios:
                any_ratio = True
                lines.append(
                    f"| Jabr {ours.capitalize()} | {len(ratios)} | {wins}/{len(ratios)} | "
                    f"{median(ratios):.3f}x | {geomean(ratios):.3f}x |"
                )
        zig_ratios = {}
        for name in ext_names:
            ratios = []
            for label, factor in valid_cases:
                ours = engines["zig"].get((label, factor, th))
                ext = engines[name].get((label, factor, th))
                if ours is not None and ext is not None:
                    ratios.append(ours["ms"] / ext["ms"])
            if ratios:
                zig_ratios[name] = ratios
        if any_ratio and zig_ratios:
            lines.append("")
            lines.append(
                f"Per-engine wins (Jabr Zig faster than that engine on valid cases, {th} thread{suffix}):"
            )
            lines.append("")
            lines.append("| external engine | Zig faster | median Zig / engine |")
            lines.append("|---|---:|---:|")
            for name, ratios in zig_ratios.items():
                wins = sum(r <= 1.0 for r in ratios)
                lines.append(
                    f"| {name} | {wins}/{len(ratios)} | {median(ratios):.3f}x |"
                )
        lines.append("")

    # Symmetric SMF suite (includes dense indefinite and small grids).
    sym_engines = {
        "julia": read_tsv(results / "julia_symmetric.tsv"),
        "zig": read_tsv(results / "zig_symmetric.tsv"),
        "smf": read_tsv(results / "smf_symmetric.tsv"),
    }
    sym_threads = sorted({key[2] for table in sym_engines.values() for key in table})
    if sym_threads:
        sym_cases = read_case_list(sym_cases_path)
        lines.append("## Symmetric Cholesky/LDLT suite (SMF comparison)")
        for th in sym_threads:
            suffix = "s" if th != 1 else ""
            lines.append("")
            lines.append(f"### {th} thread{suffix}")
            lines.append("")
            lines.append("| case | factor | Jabr Julia | Jabr Zig | SMF |")
            lines.append("|---|---|---:|---:|---:|")
            for label, factor in sym_cases:
                vals = [
                    fmt(sym_engines[name][(label, factor, th)]["ms"])
                    if (label, factor, th) in sym_engines[name]
                    else "\u2014"
                    for name in ("julia", "zig", "smf")
                ]
                lines.append(f"| {label} | {factor} | " + " | ".join(vals) + " |")

    # Residual audit.
    lines.append("")
    lines.append("## Residual audit")
    lines.append("")
    lines.append(
        "Validated residuals (square and wide solves: ||A x - b|| / ||b||; "
        "tall QR: least-squares residual)."
    )
    lines.append("")
    lines.append(
        "| engine | threads | ok rows | max residual (non-conv2d symmetric factor) |"
    )
    lines.append("|---|---:|---:|---:|")
    for name, table in engines.items():
        by_thread = {}
        for (label, factor, th), rec in table.items():
            by_thread.setdefault(th, []).append((label, factor, rec))
        for th in sorted(by_thread):
            entries = by_thread[th]
            vals = [
                rec["resid"]
                for label, factor, rec in entries
                if not (label.startswith("conv2d") and factor in ("chol", "ldlt"))
            ]
            if vals:
                lines.append(f"| {name} | {th} | {len(entries)} | {max(vals):.3e} |")

    out_md = results / "summary.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"WROTE {out_md}")


if __name__ == "__main__":
    main()
