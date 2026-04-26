from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from app.relevance import extract_features, predict_case, relevance_score


LABEL_KEYS = ("is_relevant", "is_relevant_to_current", "relevant", "should_show", "label", "ground_truth")


def load_label(prior: dict[str, Any]) -> bool | None:
    for key in LABEL_KEYS:
        if key in prior:
            return bool(prior[key])
    return None


def load_truth(payload: dict[str, Any]) -> dict[tuple[str, str], bool]:
    truth = {}
    for item in payload.get("truth", []) or []:
        case_id = item.get("case_id")
        study_id = item.get("study_id")
        if case_id is None or study_id is None:
            continue
        label = load_label(item)
        if label is not None:
            truth[(str(case_id), str(study_id))] = label
    return truth


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate deterministic relevance rules on a labeled public JSON split.")
    parser.add_argument("json_path", type=Path)
    parser.add_argument("--sweep", action="store_true", help="Print accuracy for score thresholds from -2 to 10.")
    args = parser.parse_args()

    payload = json.loads(args.json_path.read_text())
    truth = load_truth(payload)
    total = 0
    correct = 0
    true_positive = 0
    true_negative = 0
    false_positive = 0
    false_negative = 0
    skipped_labels = 0

    for case in payload.get("cases", []):
        by_study_id = {prediction["study_id"]: prediction["predicted_is_relevant"] for prediction in predict_case(case)}
        for prior in case.get("prior_studies", []) or []:
            label = truth.get((str(case.get("case_id")), str(prior.get("study_id"))), load_label(prior))
            if label is None:
                skipped_labels += 1
                continue
            prediction = by_study_id.get(prior.get("study_id"))
            total += 1
            correct += prediction is label
            if prediction is True and label is True:
                true_positive += 1
            elif prediction is False and label is False:
                true_negative += 1
            elif prediction is True and label is False:
                false_positive += 1
            elif prediction is False and label is True:
                false_negative += 1

    if total == 0:
        print(f"No labels found. Skipped {skipped_labels} priors without one of: {', '.join(LABEL_KEYS)}")
        return
    print(
        json.dumps(
            {
                "correct": correct,
                "total": total,
                "accuracy": correct / total,
                "true_positive": true_positive,
                "true_negative": true_negative,
                "false_positive": false_positive,
                "false_negative": false_negative,
                "skipped_labels": skipped_labels,
            },
            indent=2,
        )
    )

    if args.sweep:
        scored = []
        for case in payload.get("cases", []):
            current = extract_features(case.get("current_study", {}))
            for prior in case.get("prior_studies", []) or []:
                label = truth.get((str(case.get("case_id")), str(prior.get("study_id"))), load_label(prior))
                if label is None:
                    continue
                scored.append((relevance_score(current, extract_features(prior)), label))

        rows = []
        for threshold in range(-2, 11):
            tp = tn = fp = fn = 0
            for score, label in scored:
                prediction = score >= threshold
                if prediction and label:
                    tp += 1
                elif not prediction and not label:
                    tn += 1
                elif prediction and not label:
                    fp += 1
                else:
                    fn += 1
            rows.append(
                {
                    "threshold": threshold,
                    "accuracy": (tp + tn) / len(scored),
                    "tp": tp,
                    "tn": tn,
                    "fp": fp,
                    "fn": fn,
                }
            )
        print(json.dumps({"threshold_sweep": rows}, indent=2))


if __name__ == "__main__":
    main()
