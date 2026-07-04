"""
Run accuracy benchmark against a golden set.
Usage: python -m evaluation.benchmark --golden evaluation/golden_set.json
"""
import json
import argparse


def evaluate_segment(pred: dict, truth: dict) -> dict:
    return {
        "subject_correct":    pred.get("subject")    == truth.get("subject"),
        "topic_correct":      pred.get("topic")      == truth.get("topic"),
        "difficulty_correct": pred.get("difficulty") == truth.get("difficulty"),
        "confidence":         pred.get("confidence", 0.0),
        "hierarchical_score": (
            0.50 * (pred.get("subject")    == truth.get("subject")) +
            0.35 * (pred.get("topic")      == truth.get("topic")) +
            0.15 * (pred.get("difficulty") == truth.get("difficulty"))
        ),
    }


def run(predictions, ground_truth):
    n = len(predictions)
    if n == 0:
        return {}
    results = [evaluate_segment(p, g) for p, g in zip(predictions, ground_truth)]
    return {
        "n":                    n,
        "subject_accuracy":     sum(r["subject_correct"]    for r in results) / n,
        "topic_accuracy":       sum(r["topic_correct"]      for r in results) / n,
        "hierarchical_score":   sum(r["hierarchical_score"] for r in results) / n,
        "mean_confidence":      sum(r["confidence"]         for r in results) / n,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--golden", required=True)
    parser.add_argument("--predictions", required=True)
    args = parser.parse_args()

    with open(args.golden) as f:
        truth = json.load(f)
    with open(args.predictions) as f:
        preds = json.load(f)

    metrics = run(preds, truth)
    print(json.dumps(metrics, indent=2))
