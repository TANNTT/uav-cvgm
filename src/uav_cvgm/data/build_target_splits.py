"""Build the fixed target-domain splits used by every experiment.

For each target pool (UIT, TAI) we deterministically carve:
    * D_val_target  : small labelled subset to guide adaptation (CVGM/HPO/FT)
    * D_test        : strictly held-out evaluation set (capped, never tuned on)

The SAME split (controlled by ``protocol.target_splits.split_seed``) is reused
by all baselines, satisfying the fair-comparison requirement of the protocol.

Writes per-domain split lists + data.yaml files and a combined target-val yaml.
"""
from __future__ import annotations

import random
from collections import defaultdict
from pathlib import Path
from typing import List

from ..utils import get_logger, load_all_configs
from .class_mapping import build_data_yaml
from .fsutils import IMG_EXTS, write_split_list

log = get_logger("build_target_splits")


def _pool_images(pool: Path) -> List[Path]:
    img_dir = pool / "images"
    return sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS)


def _video_id(name: str) -> str:
    """Recover the source video/clip id from a frame filename.

    UIT: ``{idx}__{VIDEO}__{frame}.jpg`` -> ``{VIDEO}``
    TAI: ``{VIDEO}_frame_{idx}.png``     -> ``{VIDEO}``
    Frames from one clip are near-duplicates, so the val/test split MUST be
    disjoint at the video level to avoid temporal leakage (otherwise adaptation
    baselines like E3 'cheat' by tuning on frames adjacent to the test frames).
    """
    s = Path(name).stem
    if "__" in s:
        parts = s.split("__")
        return parts[1] if len(parts) >= 3 else parts[0]
    if "_frame_" in s:
        return s.split("_frame_")[0]
    return s


def _split_domain(name: str, pool: Path, n_val: int, max_test, seed: int, names) -> dict:
    images = _pool_images(pool)
    if not images:
        log.warning("Empty pool for %s (%s); run prepare_%s first", name, pool, name)
        return {}

    # Group frames by source video, then carve a VIDEO-DISJOINT split: the
    # smallest videos (summing to >= n_val frames) form D_val_target; every other
    # video is held out for D_test. No video appears in both sets.
    groups: dict[str, List[Path]] = defaultdict(list)
    for p in images:
        groups[_video_id(p.name)].append(p)

    # Use the smallest videos for val so the bulk of each domain stays in test;
    # require >= MIN_VAL_VIDEOS distinct clips so hyperparameter tuning is not
    # overfit to a single scene.
    MIN_VAL_VIDEOS = 3
    by_size = sorted(groups.items(), key=lambda kv: (len(kv[1]), kv[0]))
    val_videos: List[str] = []
    cum = 0
    for vid, imgs in by_size:
        if cum >= n_val and len(val_videos) >= MIN_VAL_VIDEOS:
            break
        val_videos.append(vid)
        cum += len(imgs)
    val_set = set(val_videos)

    rng = random.Random(seed)
    val_pool = [p for vid in val_videos for p in groups[vid]]
    test_pool = [p for vid, imgs in groups.items() if vid not in val_set for p in imgs]
    rng.shuffle(val_pool)
    rng.shuffle(test_pool)

    val = val_pool[:n_val]
    test = test_pool[:max_test] if max_test is not None else test_pool

    # NOTE: use ``absolute()`` (NOT ``resolve()``).  The pool images are symlinks
    # into the raw datasets; ``resolve()`` would rewrite the split entries to the
    # raw image paths, whose sibling label files still carry the *original* class
    # ids.  Keeping the pool path makes Ultralytics read the *remapped* labels in
    # ``<pool>/labels/`` (unified taxonomy), which is required for correct
    # cross-domain evaluation.
    splits = pool / "splits"
    write_split_list(splits / "val.txt", [p.absolute() for p in val])
    write_split_list(splits / "test.txt", [p.absolute() for p in test])

    build_data_yaml(pool / f"{name}_val.yaml", pool, names, val="splits/val.txt")
    build_data_yaml(pool / f"{name}_test.yaml", pool, names, val="splits/test.txt")
    log.info("%s: %d val (%d videos: %s) / %d test (%d videos) [video-disjoint]",
             name, len(val), len(val_videos), ",".join(val_videos),
             len(test), len(groups) - len(val_videos))
    return {"val": [p.absolute() for p in val], "test": [p.absolute() for p in test]}


def main() -> None:
    cfg = load_all_configs()
    ts = cfg.protocol["target_splits"]
    n_val = int(ts["val_per_domain"])
    max_test = ts["max_test_per_domain"]
    seed = int(ts["split_seed"])
    names = cfg.unified_names

    combined_val: List[Path] = []
    for name in ("uit", "tai"):
        pool = cfg.processed_root / name
        res = _split_domain(name, pool, n_val, max_test, seed, names)
        combined_val.extend(res.get("val", []))

    # Combined D_val_target (UIT + TAI) used by the CVGM outer loop.
    if combined_val:
        write_split_list(cfg.processed_root / "splits" / "target_val_combined.txt", combined_val)
        build_data_yaml(
            cfg.processed_root / "target_val_combined.yaml",
            cfg.processed_root,
            names,
            val="splits/target_val_combined.txt",
        )
        log.info("Combined D_val_target: %d images", len(combined_val))


if __name__ == "__main__":
    main()
