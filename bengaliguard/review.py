"""Audit a saved evaluation with paired uncertainty and refinement summaries."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .metrics import calibration_metrics
from .text import normalize


def load_records(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def align_predictions(reference, comparison):
    """Align strictly by crop, with writer identity and reference checks."""
    indexed = {row["crop_id"]: row for row in comparison}
    ids = {row["crop_id"] for row in reference}
    if not ids or len(ids) != len(reference) or len(indexed) != len(comparison):
        raise ValueError("Prediction files must have unique, nonempty crop IDs.")
    if ids != indexed.keys():
        raise ValueError("Prediction files must contain the same crop IDs.")
    aligned = [indexed[row["crop_id"]] for row in reference]
    for left, right in zip(reference, aligned):
        if (left["writer_id"] != right["writer_id"]
                or normalize(left["text"]) != normalize(right["text"])):
            raise ValueError(f"Writer or reference mismatch for {left['crop_id']}.")
    return aligned


def exact_errors(rows):
    return np.array(
        [normalize(row["text"]) != normalize(row["prediction"]) for row in rows],
        dtype=int,
    )


def score_array(rows):
    scores = np.array([row["score"] for row in rows], dtype=float)
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Scores must be finite error probabilities in [0, 1].")
    return scores


def calibration_pair(scores, errors):
    """Ten approximately equal-frequency bins, matching the paper."""
    order = np.argsort(scores, kind="stable")
    bins = np.array_split(order, min(10, len(order)))
    ece = sum(abs((scores[g] - errors[g]).sum()) for g in bins) / len(errors)
    return np.array([ece, np.mean((scores - errors) ** 2)])


def calibration_comparison(baseline, full, *, resamples=2000, seed=17):
    """Paired writer bootstrap conditional on fixed predictions and scores."""
    if resamples < 1:
        raise ValueError("At least one bootstrap resample is required.")
    full = align_predictions(baseline, full)
    if any(normalize(a["prediction"]) != normalize(b["prediction"])
           for a, b in zip(baseline, full)):
        raise ValueError("A scorer-only comparison requires identical predictions.")

    writers = defaultdict(list)
    for index, row in enumerate(baseline):
        writers[row["writer_id"]].append(index)
    blocks = [np.asarray(writers[key]) for key in sorted(writers)]
    if len(blocks) < 2:
        raise ValueError("The writer bootstrap requires at least two test writers.")
    y = exact_errors(baseline)
    a, b = score_array(baseline), score_array(full)
    observed = calibration_pair(b, y) - calibration_pair(a, y)
    rng = np.random.default_rng(seed)
    deltas = np.empty((resamples, 2))
    for rep in range(resamples):
        picks = rng.integers(0, len(blocks), len(blocks))
        idx = np.concatenate([blocks[i] for i in picks])
        deltas[rep] = calibration_pair(b[idx], y[idx]) - calibration_pair(a[idx], y[idx])

    result = {
        "delta": "M2_full_raw minus comparison scorer",
        "confidence_method": "paired writer percentile bootstrap, fixed trained model",
        "writers": len(blocks),
        "resamples": resamples,
        "baseline": calibration_metrics(a, y),
        "full_raw": calibration_metrics(b, y),
    }
    for i, name in enumerate(("ECE", "Brier")):
        result[name] = {
            "difference": float(observed[i]),
            "CI95": np.quantile(deltas[:, i], [0.025, 0.975]).tolist(),
        }
    return result


def refinement_counts(raw, refined):
    refined = align_predictions(raw, refined)
    changed = np.array([normalize(a["prediction"]) != normalize(b["prediction"])
                        for a, b in zip(raw, refined)])
    before, after = exact_errors(raw).astype(bool), exact_errors(refined).astype(bool)
    routed = np.array([bool(row["refined"]) for row in refined])
    return {
        "test_crops": len(raw),
        "refined": int(routed.sum()),
        "changed_predictions": int(changed.sum()),
        "corrected_exact_match_errors": int((before & ~after).sum()),
        "introduced_exact_match_errors": int((~before & after).sum()),
        "changed_but_both_incorrect": int((changed & before & after).sum()),
    }


def report(eval_dir, *, resamples=2000, seed=17):
    eval_dir = Path(eval_dir)
    full = load_records(eval_dir / "M2_full_raw_test.jsonl")
    baseline = load_records(eval_dir / "confidence_logistic_test.jsonl")
    refined = load_records(eval_dir / "M4_full_refined_test.jsonl")
    result = {
        "raw_full_vs_confidence_logistic": calibration_comparison(
            baseline, full, resamples=resamples, seed=seed),
        "refinement": refinement_counts(full, refined),
    }
    fit_path = eval_dir / "score_fit_raw.jsonl"
    if fit_path.is_file():
        fit = load_records(fit_path)
        heldout_writers = {row["writer_id"] for row in full}
        if not fit or heldout_writers.intersection(row["writer_id"] for row in fit):
            raise ValueError("Constant scorer must use a nonempty writer-disjoint score-fit split.")
        rate = float(exact_errors(fit).mean())
        constant = [dict(row, score=rate) for row in full]
        result["constant_fit_error_rate"] = rate
        result["raw_full_vs_constant"] = calibration_comparison(
            constant, full, resamples=resamples, seed=seed)
    else:
        result["constant_baseline_status"] = "Requires raw score-fit predictions from a fresh evaluation."
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    result = report(args.eval_dir, resamples=args.resamples, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(args.out)


if __name__ == "__main__":
    main()
