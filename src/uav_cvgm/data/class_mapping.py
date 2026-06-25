"""Utilities to remap per-dataset class ids onto the unified taxonomy and to
write Ultralytics ``data.yaml`` files."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import yaml


def remap_label_line(line: str, mapping: Dict[int, int]) -> str | None:
    """Remap a single YOLO label line's class id via ``mapping``.

    Args:
        line: ``"<cls> <xc> <yc> <w> <h>"`` (normalised xywh).
        mapping: original-id -> unified-id; -1 drops the box.

    Returns:
        The remapped line (with trailing newline) or ``None`` if dropped/invalid.
    """
    parts = line.split()
    if len(parts) < 5:
        return None
    try:
        src_cls = int(float(parts[0]))
    except ValueError:
        return None
    dst_cls = mapping.get(src_cls)
    if dst_cls is None or dst_cls < 0:
        return None
    return " ".join([str(dst_cls), *parts[1:5]]) + "\n"


def remap_label_file(src: Path, dst: Path, mapping: Dict[int, int]) -> int:
    """Remap a whole YOLO label file. Returns number of boxes kept."""
    kept: List[str] = []
    if src.exists():
        for ln in src.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            out = remap_label_line(ln, mapping)
            if out is not None:
                kept.append(out)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("".join(kept), encoding="utf-8")
    return len(kept)


def build_data_yaml(
    out_path: Path,
    dataset_root: Path,
    names: Dict[int, str],
    train: str | None = None,
    val: str | None = None,
    test: str | None = None,
) -> None:
    """Write an Ultralytics-compatible data.yaml using absolute paths.

    Ultralytics' ``check_det_dataset`` requires both ``train`` and ``val`` keys
    even for evaluation-only configs, so when ``train`` is omitted we mirror the
    ``val`` (or ``test``) split into it; this is harmless for ``model.val()``.
    """
    doc: Dict[str, object] = {"path": str(dataset_root), "names": {int(k): v for k, v in names.items()}}
    doc["train"] = train if train is not None else (val if val is not None else test)
    if val is not None:
        doc["val"] = val
    if test is not None:
        doc["test"] = test
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        yaml.safe_dump(doc, fh, sort_keys=False, allow_unicode=True)
