"""Filesystem helpers shared by the dataset preparation scripts."""
from __future__ import annotations

import os
from pathlib import Path


def symlink(src: Path, dst: Path, overwrite: bool = False) -> None:
    """Create a symlink ``dst -> src`` (images are never copied)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        if not overwrite:
            return
        dst.unlink()
    os.symlink(os.path.realpath(src), dst)


def write_split_list(path: Path, image_paths) -> None:
    """Write a newline-separated list of (absolute) image paths."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(str(p) for p in image_paths) + "\n", encoding="utf-8")


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
