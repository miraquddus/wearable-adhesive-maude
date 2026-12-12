"""Score the keyword baseline and the LLM classifier against the hand-labeled gold set.

Usage: python -m wearables.evaluate
Writes reports/classifier_evaluation.json and prints a summary.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
)

from .config import LABELS


def score(gold: pd.Series, pred: pd.Series) -> dict:
    labels = list(LABELS)
    return {
        "n": int(len(gold)),
        "accuracy": round(accuracy_score(gold, pred), 3),
        "cohen_kappa": round(cohen_kappa_score(gold, pred, labels=labels), 3),
        "macro_f1": round(f1_score(gold, pred, labels=labels, average="macro", zero_division=0), 3),
        "per_class": {
            k: {m: round(v, 3) for m, v in d.items()}
            for k, d in classification_report(gold, pred, labels=labels, output_dict=True,
                                              zero_division=0).items()
            if k in labels
        },
        "confusion_matrix": {"labels": labels,
                             "matrix": confusion_matrix(gold, pred, labels=labels).tolist()},
    }


def evaluate(processed: Path, gold_path: Path) -> dict:
    gold = pd.read_csv(gold_path, dtype=str)
    kw = pd.read_csv(processed / "labels_keyword.csv", dtype=str)
    df = gold.merge(kw, on="mdr_report_key", how="left")
    result = {"n_gold": int(len(gold)), "keyword": score(df["label"], df["kw_label"].fillna("not_adhesive_related"))}

    llm_path = processed / "labels_llm.csv"
    if llm_path.exists():
        llm = pd.read_csv(llm_path, dtype=str)
        both = df.merge(llm, on="mdr_report_key", how="inner")
        result["llm"] = score(both["label"], both["llm_label"])
        result["llm_coverage"] = round(len(both) / len(gold), 3)
        result["keyword_vs_llm_agreement"] = round(float((both["kw_label"] == both["llm_label"]).mean()), 3)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=Path("data/processed"))
    parser.add_argument("--gold", type=Path, default=Path("data/labels/gold.csv"))
    parser.add_argument("--out", type=Path, default=Path("reports/classifier_evaluation.json"))
    args = parser.parse_args()
    if not args.gold.exists():
        raise SystemExit("No gold labels yet: run `python -m wearables.label` first.")
    result = evaluate(args.processed, args.gold)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    for name in ("keyword", "llm"):
        if name in result:
            r = result[name]
            print(f"{name:8s} n={r['n']}  accuracy={r['accuracy']}  kappa={r['cohen_kappa']}  macro-F1={r['macro_f1']}")


if __name__ == "__main__":
    main()
