#!/usr/bin/env python3
"""Evaluate close-VQA CSV predictions using only the Python standard library."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


ABSTENTION_LABELS = frozenset({"UNKNOWN", "ABSTAIN", "UNANSWERED", "NONE", "NULL", "N/A", "NA"})


@dataclass(frozen=True)
class Prediction:
    identifier: str
    gold: str
    pred: str | None
    status: str
    groups: dict[str, str]


def normalize_label(value: str) -> str:
    """Normalize whitespace and letter case without converting numeric labels."""
    return value.strip().upper()


def label_sort_key(value: str) -> tuple[int, int, str]:
    return (0, int(value), value) if value.isdecimal() else (1, 0, value)


def read_predictions(path: Path, extra_labels: Sequence[str] = ()) -> tuple[list[Prediction], list[str]]:
    """Load labels and identifiers as strings, rejecting ambiguous input rows."""
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames or []
        if len(columns) != len(set(columns)):
            raise ValueError("The predictions CSV contains duplicate column names.")
        if not {"gold", "pred"}.issubset(columns):
            raise ValueError("The predictions CSV must contain gold and pred columns.")
        if not {"public_vqa_id", "ID"}.intersection(columns):
            raise ValueError("The predictions CSV must contain public_vqa_id or ID.")

        raw_rows: list[tuple[str, str, str, dict[str, str]]] = []
        seen: set[str] = set()
        for row in reader:
            line = reader.line_num
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"Malformed CSV row ending on line {line}: column count does not match the header.")
            identifier = (row.get("public_vqa_id") or "").strip() or (row.get("ID") or "").strip()
            if not identifier:
                raise ValueError(f"Missing question identifier on line {line}.")
            if identifier in seen:
                raise ValueError(f"Duplicate question identifier {identifier!r} on line {line}.")
            seen.add(identifier)
            gold = normalize_label(row["gold"])
            if not gold or gold in ABSTENTION_LABELS:
                raise ValueError(f"Missing or invalid gold label for {identifier!r} on line {line}.")
            groups = {column: row[column].strip() or "unspecified" for column in ("Broad", "Narrow", "focus") if column in row}
            raw_rows.append((identifier, gold, normalize_label(row["pred"]), groups))

    if not raw_rows:
        raise ValueError("The predictions CSV contains no prediction rows (n=0).")
    declared = {normalize_label(label) for label in extra_labels}
    if "" in declared or declared.intersection(ABSTENTION_LABELS):
        raise ValueError("--labels must contain nonempty answer labels, excluding abstention markers.")
    valid_labels = {gold for _, gold, _, _ in raw_rows} | declared
    predictions: list[Prediction] = []
    for identifier, gold, raw_pred, groups in raw_rows:
        if not raw_pred:
            status = "empty"
        elif raw_pred in ABSTENTION_LABELS:
            status = "unknown"
        elif raw_pred not in valid_labels:
            status = "invalid"
        else:
            status = "answered"
        predictions.append(Prediction(identifier, gold, raw_pred if status == "answered" else None, status, groups))
    return predictions, sorted(valid_labels, key=label_sort_key)


def class_metrics(predictions: Sequence[Prediction], labels: Sequence[str]) -> dict[str, Any]:
    """Count abstentions as false negatives and macro-average supported gold classes."""
    support = Counter(item.gold for item in predictions)
    predicted = Counter(item.pred for item in predictions if item.pred is not None)
    true_positive = Counter(item.gold for item in predictions if item.pred == item.gold)
    per_class: dict[str, Any] = {}
    for label in labels:
        tp = true_positive[label]
        fp = predicted[label] - tp
        fn = support[label] - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / support[label] if support[label] else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
        per_class[label] = {"support": support[label], "tp": tp, "fp": fp, "fn": fn,
                            "precision": precision, "recall": recall, "f1": f1}
    supported = [per_class[label] for label in labels if support[label]]
    n = len(predictions)
    n_correct = sum(true_positive.values())
    accuracy = n_correct / n if n else None
    return {
        "n": n,
        "n_correct": n_correct,
        "n_incorrect": n - n_correct,
        "overall_acc": accuracy,
        "acc": accuracy,
        "macro_f1": sum(item["f1"] for item in supported) / len(supported) if supported else None,
        "balanced_acc": sum(item["recall"] for item in supported) / len(supported) if supported else None,
        "per_class": per_class,
    }


def evaluate(predictions: Sequence[Prediction], labels: Sequence[str]) -> dict[str, Any]:
    if not predictions:
        raise ValueError("Cannot evaluate an empty prediction set (n=0).")
    report = class_metrics(predictions, labels)
    answered = [item for item in predictions if item.pred is not None]
    counts = Counter(item.status for item in predictions)
    report.update({
        "scoring_method": "exact_normalized_label_match",
        "labels": list(labels),
        "supported_gold_labels": [label for label in labels if report["per_class"][label]["support"]],
        "n_answered": len(answered),
        "skipped_no_answer": len(predictions) - len(answered),
        "coverage": len(answered) / len(predictions),
        "prediction_status_counts": {status: counts[status] for status in ("answered", "empty", "unknown", "invalid")},
        "answered_only": class_metrics(answered, labels),
    })
    for column, key in (("Broad", "by_broad"), ("Narrow", "by_narrow"), ("focus", "by_focus")):
        groups: dict[str, list[Prediction]] = defaultdict(list)
        for item in predictions:
            if column in item.groups:
                groups[item.groups[column]].append(item)
        if groups:
            report[key] = {name: class_metrics(items, labels) for name, items in sorted(groups.items())}
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True, help="CSV with ID/public_vqa_id, gold, and pred.")
    parser.add_argument("--out", type=Path, required=True, help="Destination JSON report.")
    parser.add_argument("--labels", nargs="+", default=[], help="Additional valid option labels absent from the gold column.")
    args = parser.parse_args(argv)
    try:
        if args.predictions.resolve() == args.out.resolve():
            raise ValueError("--out must differ from --predictions.")
        predictions, labels = read_predictions(args.predictions, args.labels)
        report = evaluate(predictions, labels)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    print(f"n={report['n']} accuracy={report['overall_acc']:.4f} coverage={report['coverage']:.4f}")
    print(f"Report: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
