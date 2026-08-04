"""Per-image pixel-size utilities.

The correct pixel size is per-image, read from each TIFF's XResolution tag
(images were acquired at different magnifications). Validated on HMAD R1:
per-image scale makes auto mito median area = 0.118 µm² vs manual 0.102, whereas
a flat 11.1 nm/px gives 0.202 (~2x too large). All µm measurements are rescaled
from the stored pixel counts, so no re-segmentation is needed.
"""
import glob
import numpy as np, tifffile
from pathlib import Path

def build_scale_map(image_root, clamp_min=5.0):
    """stem -> nm/px from XResolution.

    Implausible tags (< clamp_min nm/px, e.g. 1.97 — a 4 µm field of view, far too
    zoomed-in for LD/mito counting) are corrupted metadata; they are replaced with
    the median of the valid (>= clamp_min) values for this image set.
    """
    sm = {}
    for p in glob.glob(f"{image_root}/**/*.tif", recursive=True):
        try:
            with tifffile.TiffFile(p) as t:
                n, d = t.pages[0].tags['XResolution'].value
                sm[Path(p).stem] = 1e7 / (n / d)
        except Exception:
            pass
    valid = [v for v in sm.values() if v >= clamp_min]
    med = float(np.median(valid)) if valid else 7.86
    bad = [k for k, v in sm.items() if v < clamp_min]
    if bad:
        print(f"  clamp: {len(bad)} image(s) with implausible nm/px (<{clamp_min}) "
              f"-> set to median {med:.2f}: {bad}")
    sm = {k: (v if v >= clamp_min else med) for k, v in sm.items()}
    return sm

def rescale_objs_lm(objs, lm, scale):
    """Rescale area/length/width/perimeter/contact columns in place from *_px,
    using per-image nm/px. Returns the median scale (used as fallback)."""
    med = float(np.median(list(scale.values()))) if scale else 7.86
    so = objs["image"].map(lambda i: scale.get(i, med) / 1000.0)
    objs["area_um2"]     = objs["area_px"]     * so**2
    objs["length_um"]    = objs["length_px"]   * so
    objs["width_um"]     = objs["width_px"]    * so
    objs["perimeter_um"] = objs["perimeter_px"]* so
    sl = lm["image"].map(lambda i: scale.get(i, med) / 1000.0)
    if "contact_length_px" in lm:  lm["contact_length_um"] = lm["contact_length_px"] * sl
    if "mito_perimeter_px" in lm:  lm["mito_perimeter_um"] = lm["mito_perimeter_px"] * sl
    return med

def frame_um2_map(images, scale, med):
    """Per-image full-frame area in µm² (2048 px square)."""
    return {img: (2048 * scale.get(img, med) / 1000.0) ** 2 for img in images}
