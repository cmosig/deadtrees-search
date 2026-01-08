from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Tuple

import numpy as np
import rasterio
from PIL import Image
from rasterio.windows import Window


@dataclass
class PatchMetadata:
    patch_id: str
    orthophoto_id: str
    x0: int
    y0: int
    x1: int
    y1: int
    epsg: str
    model_id: str
    file_path: str


def iter_patches(
    tif_path: Path,
    orthophoto_id: str,
    window_w: int,
    window_h: int,
    stride_w: int,
    stride_h: int,
    out_size: int,
    epsg: str,
    nodata_threshold: float,
) -> Iterator[Tuple[Image.Image, PatchMetadata]]:
    """
    Yield PIL images and metadata for each patch in the orthophoto.
    Skips patches where > nodata_threshold fraction is nodata.
    """
    with rasterio.open(tif_path) as src:
        width, height = src.width, src.height
        band_indexes = [1, 2, 3] if src.count >= 3 else list(range(1, src.count + 1))

        for y in range(0, height - window_h + 1, stride_h):
            for x in range(0, width - window_w + 1, stride_w):
                window = Window(x, y, window_w, window_h)
                data = src.read(
                    indexes=band_indexes,
                    window=window,
                    masked=True,
                    out_shape=(
                        len(band_indexes),
                        out_size,
                        out_size,
                    ),
                )

                nodata_fraction = float(np.mean(np.all(data.mask, axis=0)))
                if nodata_fraction > nodata_threshold:
                    continue

                arr = np.where(data.mask, 0, data.data)
                arr = np.moveaxis(arr, 0, -1)
                arr = np.clip(arr, 0, 255).astype(np.uint8)

                img = Image.fromarray(arr)

                meta = PatchMetadata(
                    patch_id="",
                    orthophoto_id=orthophoto_id,
                    x0=int(x),
                    y0=int(y),
                    x1=int(x + window_w),
                    y1=int(y + window_h),
                    epsg=epsg,
                    model_id="",
                    file_path=str(tif_path),
                )
                yield img, meta
