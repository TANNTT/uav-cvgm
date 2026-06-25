"""E1 - Zero-shot baseline (Claim: reference point).

Evaluate the source-trained YOLOv26s directly on the held-out UIT-ADrone and TAI
test sets with no adaptation. Serves as the baseline row of Tables A/B/C.
"""
from __future__ import annotations

import argparse

from _common import (evaluate_on_targets, log, save_result, set_seed,
                     source_ckpt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--weights", default=None)
    args = ap.parse_args()

    set_seed(args.seed)
    weights = args.weights or str(source_ckpt(args.seed))
    args.weights = weights
    log.info("E1 zero-shot eval with %s", args.weights)
    targets = evaluate_on_targets(args.weights, args.seed, split="test")
    save_result("e1_zero_shot", args.seed, {"method": "zero_shot", "targets": targets})


if __name__ == "__main__":
    main()
