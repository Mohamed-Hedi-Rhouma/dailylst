#!/usr/bin/env python
"""Look at the downloaded ECOSTRESS passes of one aoi: lst, cloud mask and lst error.

Run:     python -m dailylst.data.preview_ecostress
"""

import json                                      # metadata file
from pathlib import Path                         # file paths

import matplotlib.pyplot as plt                  # figures
import numpy as np                               # arrays
import rasterio                                  # geotiff

# =============================================================================
# Config
# =============================================================================
OUT_DIR = "ecostress_lst"   # download root of download_ecostress.py
AOI = "31TFJ_24"                                 # aoi to look at
NB_PASSES = 4                                    # passes shown, clearest first
FILL = -9999.0                                   # no data
LST, LST_ERR, CLOUD = 0, 1, 3                    # band index in ecostress.tif


# =============================================================================
# Read
# =============================================================================
def read_pass(path: Path) -> np.ndarray:
    """Every band of one pass, nan where no data."""
    with rasterio.open(path) as f:
        bands = f.read().astype(np.float32)
    bands[bands == FILL] = np.nan
    return bands


def clearest(aoi_dir: Path, n: int) -> list[tuple[str, dict]]:
    """The n clearest passes from metadata.json."""
    passes = json.loads((aoi_dir / "metadata.json").read_text())["acquisitions"]
    ranked = sorted(passes.items(), key=lambda item: item[1]["clear"], reverse=True)
    return [(key, p) for key, p in ranked if p["downloaded"]][:n]


# =============================================================================
# Main
# =============================================================================
def main():
    aoi_dir = Path(OUT_DIR) / "test" / AOI
    chosen = clearest(aoi_dir, NB_PASSES)
    figure, axes = plt.subplots(len(chosen), 3, figsize=(12, 3.6 * len(chosen)), squeeze=False)

    for row, (key, info) in enumerate(chosen):
        bands = read_pass(aoi_dir / key / "ecostress.tif")
        cloud = np.nan_to_num(bands[CLOUD]).astype(int) & 1          # bit 0: cloud
        lst = np.where(cloud == 1, np.nan, bands[LST])                 # cloud pixels hidden
        print(f"{key} | local {info['local_hour']:.1f} h | clear {info['clear']:.2f} | "
              f"lst {np.nanmin(lst):.1f}-{np.nanmax(lst):.1f} K, mean {np.nanmean(lst):.1f} K")

        low, high = np.nanpercentile(lst, [2, 98])
        shown = axes[row, 0].imshow(lst, cmap="inferno", vmin=low, vmax=high)
        figure.colorbar(shown, ax=axes[row, 0], label="K")
        axes[row, 0].set_title(f"lst | {key} | {info['local_hour']:.1f} h")
        axes[row, 1].imshow(cloud, cmap="gray", vmin=0, vmax=1)
        axes[row, 1].set_title("cloud (white)")
        error = axes[row, 2].imshow(bands[LST_ERR], cmap="viridis")
        figure.colorbar(error, ax=axes[row, 2], label="K")
        axes[row, 2].set_title("lst error")

    for ax in axes.flat:
        ax.set_xticks([]), ax.set_yticks([])
    figure.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
