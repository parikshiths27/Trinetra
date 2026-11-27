"""Evaluate labeled held-out cosine pairs; never claim accuracy without ground truth."""
import argparse
import json
import math
from pathlib import Path


def evaluate(pairs, thresholds):
    if not pairs or any(type(p.get("same_identity")) is not bool or
            type(p.get("similarity")) not in (int, float) or not math.isfinite(p["similarity"]) or
            not -1 <= p["similarity"] <= 1 for p in pairs):
        raise ValueError("Pairs need finite cosine similarity and boolean same_identity ground truth")
    same = [p["similarity"] for p in pairs if p["same_identity"]]
    different = [p["similarity"] for p in pairs if not p["same_identity"]]
    if not same or not different:
        raise ValueError("Both same-identity and different-identity held-out pairs are required")
    return [dict(threshold=t, same_pairs=len(same), different_pairs=len(different),
                 false_accept_rate=sum(s >= t for s in different)/len(different),
                 false_reject_rate=sum(s < t for s in same)/len(same)) for t in thresholds]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", required=True, help="JSON array: similarity, same_identity")
    parser.add_argument("--thresholds", nargs="+", type=float, default=[.4, .5, .6, .7])
    args = parser.parse_args()
    if not all(math.isfinite(t) and -1 <= t <= 1 for t in args.thresholds):
        parser.error("Thresholds must be finite cosines")
    print(json.dumps(evaluate(json.loads(Path(args.pairs).read_text(encoding="utf-8")), args.thresholds), indent=2))


if __name__ == "__main__":
    main()
