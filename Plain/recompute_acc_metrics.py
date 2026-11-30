#!/usr/bin/env python3
"""Recompute accuracy_delta / flips / f1_delta after OOR-as-wrong metric change.

Preserves leading ``**`` markers on Pareto CSV rows (matched by scheme).
Also refreshes ``picture/evol_low_high.json``.
"""
from __future__ import annotations

import argparse
import ast
import csv
import io
import json
import os
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from evolution_infer import SchemeEvaluator, fmt_flips_pct  # noqa: E402
from poly_model_inference import fmt_metric_delta  # noqa: E402

TASKS = ("mrpc", "rte", "sst2", "cola", "qnli", "mnli")


def _parse_scheme(raw: str) -> list[int]:
    s = str(raw).strip()
    try:
        val = json.loads(s)
    except json.JSONDecodeError:
        val = ast.literal_eval(s)
    return [int(x) for x in val]


def _load_csv_rows(path: Path) -> tuple[list[str], list[dict], set[tuple[int, ...]]]:
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    if not lines:
        raise ValueError(f"empty csv: {path}")
    header = next(csv.reader([lines[0]]))
    rows: list[dict] = []
    starred: set[tuple[int, ...]] = set()
    for line in lines[1:]:
        if not line.strip():
            continue
        is_star = line.startswith("**")
        body = line[2:] if is_star else line
        fields = next(csv.reader([body]))
        if len(fields) != len(header):
            raise ValueError(
                f"{path}: field count {len(fields)} != header {len(header)} "
                f"(star={is_star})"
            )
        row = dict(zip(header, fields))
        scheme = _parse_scheme(row["scheme"])
        key = tuple(scheme)
        row["_scheme_list"] = scheme
        rows.append(row)
        if is_star:
            starred.add(key)
    return header, rows, starred


def _write_csv(
    path: Path,
    header: list[str],
    rows: list[dict],
    starred: set[tuple[int, ...]],
) -> None:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(header)
    out_lines = [buf.getvalue().rstrip("\r\n")]
    for row in rows:
        scheme = row["_scheme_list"]
        key = tuple(scheme)
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow([row[h] for h in header])
        line = buf.getvalue().rstrip("\r\n")
        if key in starred:
            line = "**" + line
        out_lines.append(line)
    path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")


def _refresh_rows(
    task: str,
    rows: list[dict],
    evaluator: SchemeEvaluator,
) -> None:
    from cost import compute_scheme_cost

    cache: dict[tuple[int, ...], object] = {}
    n = len(rows)
    for i, row in enumerate(rows, start=1):
        scheme = row["_scheme_list"]
        key = tuple(scheme)
        if key not in cache:
            cache[key] = evaluator.evaluate_for_scheme(scheme)
        m = cache[key]
        if "accuracy_delta" in row:
            row["accuracy_delta"] = fmt_metric_delta(m.accuracy_delta)
        if "loss_delta" in row:
            row["loss_delta"] = f"{m.loss_delta:.8f}"
        if "output_kl" in row:
            row["output_kl"] = f"{m.output_kl:.8f}"
        if "oor_count" in row:
            row["oor_count"] = str(int(m.oor_count))
        if "flips_pct" in row:
            row["flips_pct"] = fmt_flips_pct(m.flips_pct)
        if "f1_delta" in row and task == "mrpc":
            row["f1_delta"] = (
                fmt_metric_delta(m.f1_delta)
                if m.f1_delta is not None
                else ""
            )
        if "total_depth" in row:
            row["total_depth"] = str(int(compute_scheme_cost(task, scheme)))
        if "scheme" in row:
            row["scheme"] = str(list(scheme)).replace(" ", "")
            # keep readable spaces like original? original has spaces after commas
            row["scheme"] = "[" + ", ".join(str(x) for x in scheme) + "]"
        if i % max(1, n // 5) == 0 or i == n:
            print(f"    {i}/{n} schemes", flush=True)


def _csv_targets() -> list[tuple[Path, str]]:
    out: list[tuple[Path, str]] = []
    for split in ("calib", "validation"):
        for task in TASKS:
            p = _REPO / "results" / "evolution_results" / f"{task}_pareto_{split}.csv"
            if p.is_file():
                out.append((p, split))
            p = (
                _REPO
                / "results"
                / "evolution_kl_results"
                / f"{task}_pareto_kl_{split}.csv"
            )
            if p.is_file():
                out.append((p, split))
    return out


def recompute_csvs(*, tasks: list[str], splits: list[str]) -> None:
    targets = [
        (p, sp)
        for p, sp in _csv_targets()
        if sp in splits and any(p.name.startswith(t + "_") for t in tasks)
    ]
    # group by (task, split)
    groups: dict[tuple[str, str], list[Path]] = {}
    for p, sp in targets:
        task = p.name.split("_")[0]
        groups.setdefault((task, sp), []).append(p)

    for (task, split), paths in sorted(groups.items()):
        print(f"\n=== {task} / {split} ({len(paths)} csv) ===", flush=True)
        t0 = time.perf_counter()
        # Full split (do not use SchemeEvaluator default eval_samples=256).
        evaluator = SchemeEvaluator(
            task, eval_split=split, eval_samples=None
        )
        print(
            f"  baseline_acc={evaluator.baseline_acc:.6f}  "
            f"({evaluator.eval_desc})",
            flush=True,
        )
        for path in paths:
            print(f"  refresh {path.relative_to(_REPO)}", flush=True)
            header, rows, starred = _load_csv_rows(path)
            print(f"    rows={len(rows)} starred={len(starred)}", flush=True)
            _refresh_rows(task, rows, evaluator)
            _write_csv(path, header, rows, starred)
            print(f"    wrote starred={len(starred)} preserved", flush=True)
        print(f"  done ({time.perf_counter() - t0:.1f}s)", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--tasks",
        nargs="*",
        default=list(TASKS),
        help="subset of tasks",
    )
    ap.add_argument(
        "--splits",
        nargs="*",
        default=["calib", "validation"],
        choices=["calib", "validation"],
    )
    ap.add_argument(
        "--skip-low-high",
        action="store_true",
        help="do not regenerate picture/evol_low_high.json",
    )
    ap.add_argument(
        "--only-low-high",
        action="store_true",
        help="only regenerate evol_low_high.json",
    )
    args = ap.parse_args()
    os.chdir(_REPO)
    if not args.only_low_high:
        recompute_csvs(tasks=list(args.tasks), splits=list(args.splits))
    if not args.skip_low_high:
        print("\n=== picture/evol_low_high.json ===", flush=True)
        rc = os.system(
            f"{sys.executable} picture/evol_low_high.py "
            f"--split validation --cost-mode bts"
        )
        if rc != 0:
            return int(rc >> 8) or 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
