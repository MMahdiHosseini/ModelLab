"""Readers for evaluation datasets (image-folder zip, text CSV)."""
from __future__ import annotations

import io
import zipfile
from typing import IO

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

IMG_EXT = {"png", "jpg", "jpeg", "webp", "bmp", "gif", "tif", "tiff"}
MAX_ZIP_BYTES = 800 * 1024 * 1024
MAX_FILE_BYTES = 25 * 1024 * 1024


def _norm(s: str) -> str:
    return str(s).strip().lower()


def read_image_zip(fileobj: IO[bytes], class_names: list[str], max_images: int = 5000) -> tuple[list[Image.Image], np.ndarray, dict]:
    """ZIP with one folder per class (``<class>/<image>``). The folder name must equal a class name.

    Images are decoded in memory (nothing is extracted to disk). Returns (images, labels, info).
    """
    lookup = {_norm(c): i for i, c in enumerate(class_names)}
    images: list[Image.Image] = []
    labels: list[int] = []
    unknown: dict[str, int] = {}
    skipped = 0
    with zipfile.ZipFile(fileobj) as z:
        infos = [i for i in z.infolist() if not i.is_dir() and "__MACOSX" not in i.filename and not i.filename.split("/")[-1].startswith(".")]
        if sum(i.file_size for i in infos) > MAX_ZIP_BYTES:
            raise ValueError("The zip is larger than 800 MB when uncompressed.")
        for info in infos:
            parts = info.filename.replace("\\", "/").split("/")
            if len(parts) < 2 or parts[-1].rsplit(".", 1)[-1].lower() not in IMG_EXT:
                continue
            folder = _norm(parts[-2])
            if folder not in lookup:
                unknown[parts[-2]] = unknown.get(parts[-2], 0) + 1
                continue
            if info.file_size > MAX_FILE_BYTES or len(images) >= max_images:
                skipped += 1
                continue
            try:
                im = Image.open(io.BytesIO(z.read(info)))
                im = ImageOps.exif_transpose(im).convert("RGB")
            except Exception:
                skipped += 1
                continue
            images.append(im)
            labels.append(lookup[folder])
    if not images:
        found = ", ".join(sorted(unknown)[:8]) or "none"
        raise ValueError(f"No images matched the class names {class_names[:8]}. Folders found in the zip: {found}.")
    return images, np.asarray(labels, dtype=int), {"unknown_folders": unknown, "skipped": skipped}


def read_text_csv(df: pd.DataFrame, text_col: str, label_col: str, class_names: list[str], max_rows: int = 50000) -> tuple[list[str], np.ndarray, dict]:
    df = df[[text_col, label_col]].dropna().head(max_rows)
    lookup = {_norm(c): i for i, c in enumerate(class_names)}
    labs = df[label_col]
    if pd.api.types.is_numeric_dtype(labs) and labs.between(0, len(class_names) - 1).all():
        y = labs.to_numpy(dtype=int)
    else:
        mapped = labs.map(lambda v: lookup.get(_norm(v)))
        bad = labs[mapped.isna()].astype(str).unique()[:5]
        if len(bad):
            raise ValueError(f"Labels not found in the model's classes {class_names[:8]}: {list(bad)}")
        y = mapped.to_numpy(dtype=int)
    return df[text_col].astype(str).tolist(), y, {"rows": len(df)}
