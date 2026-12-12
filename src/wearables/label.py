"""Hand-label a stratified random sample of narratives to create the gold standard.

Usage: python -m wearables.label [--n 200]
Shows one narrative at a time; type the number of the label. Progress is saved after every
answer to data/labels/gold.csv, so you can stop and resume. The labels are your own judgment:
read data/labels/GUIDELINES.md first and apply it consistently.
"""

from __future__ import annotations

import argparse
import csv
import random
import textwrap
from collections import defaultdict
from pathlib import Path

from .config import FACTORS, LABELS

GOLD_SEED = 7


def pick_sample(rows: list[dict[str, str]], n: int, seed: int = GOLD_SEED) -> list[dict[str, str]]:
    """Equal numbers per device group (as far as each group allows), in a fixed random order."""
    rng = random.Random(seed)
    by_group: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        if (r.get("narrative") or "").strip():
            by_group[r["group"]].append(r)
    for g in by_group.values():
        rng.shuffle(g)
    picked: list[dict[str, str]] = []
    while len(picked) < n and any(by_group.values()):
        for g in sorted(by_group):
            if by_group[g] and len(picked) < n:
                picked.append(by_group[g].pop())
    return picked


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=Path("data/processed/reports_sample.csv"))
    parser.add_argument("--gold", type=Path, default=Path("data/labels/gold.csv"))
    parser.add_argument("--n", type=int, default=200)
    args = parser.parse_args()

    rows = list(csv.DictReader(args.reports.open(encoding="utf-8")))
    sample = pick_sample(rows, args.n)
    labeled = set()
    if args.gold.exists():
        labeled = {r["mdr_report_key"] for r in csv.DictReader(args.gold.open(encoding="utf-8"))}
    else:
        args.gold.parent.mkdir(parents=True, exist_ok=True)
        args.gold.write_text("mdr_report_key,group,label,factors\n")

    labels = list(LABELS)
    factor_keys = list(FACTORS)
    todo = [r for r in sample if r["mdr_report_key"] not in labeled]
    print(f"{len(labeled)} already labeled, {len(todo)} to go. Type q to quit.\n")

    for i, row in enumerate(todo, 1):
        print("=" * 80)
        print(f"[{i}/{len(todo)}] {row['group']} | {row['brand_name']} | {row['date_received']}")
        print(textwrap.fill(row["narrative"], 100))
        print()
        for j, lab in enumerate(labels, 1):
            print(f"  {j}. {lab}")
        answer = input("Label number: ").strip().lower()
        if answer == "q":
            break
        if not answer.isdigit() or not 1 <= int(answer) <= len(labels):
            print("Skipped (not a valid number).")
            continue
        print("Factors (numbers separated by spaces, Enter for none): " +
              ", ".join(f"{j}={f}" for j, f in enumerate(factor_keys, 1)))
        f_answer = input("> ").split()
        chosen = [factor_keys[int(x) - 1] for x in f_answer if x.isdigit() and 1 <= int(x) <= len(factor_keys)]
        with args.gold.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([row["mdr_report_key"], row["group"], labels[int(answer) - 1], ";".join(chosen)])


if __name__ == "__main__":
    main()
