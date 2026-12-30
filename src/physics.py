import cv2
import numpy as np

PHOTOMETRIC_METHODS = ("lunar_lambert", "lommel_seeliger", "lambert", "raw")


def compute_photometric_factor(incidence_deg, emission_deg, method="lunar_lambert", lunar_lambert_L=0.7):
    """Return the photometric attenuation factor f(i, e) such that corrected = raw / f(i, e)."""
    if method not in PHOTOMETRIC_METHODS:
        raise ValueError(f"Method must be one of {PHOTOMETRIC_METHODS}, got '{method}'.")
    if method == "raw":
        return 1.0

    cos_i = float(max(np.cos(np.radians(float(incidence_deg))), 1e-4))
    cos_e = float(max(np.cos(np.radians(float(emission_deg))), 1e-4))

    if method == "lambert":
        factor = cos_i
    elif method == "lommel_seeliger":
        factor = cos_i / (cos_i + cos_e)
    else:  # lunar_lambert (McEwen-style hybrid)
        L = float(np.clip(lunar_lambert_L, 0.0, 1.0))
        factor = L * (cos_i / (cos_i + cos_e)) + (1.0 - L) * cos_i

    return float(max(factor, 1e-4))


def destripe_pushbroom(image_array):
    """Remove vertical pushbroom striping using robust column medians while ignoring 0 nodata."""
    arr = np.asarray(image_array, dtype=np.float32).copy()
    valid = np.isfinite(arr) & (arr > 0)
    if not np.any(valid):
        return arr

    global_med = float(np.median(arr[valid]))
    if global_med <= 0:
        return arr

    cols = arr.shape[1]
    for c in range(cols):
        col_mask = valid[:, c]
        if np.count_nonzero(col_mask) >= 5:
            col_med = float(np.median(arr[col_mask, c]))
            if col_med > 1e-4:
                gain = float(np.clip(global_med / col_med, 0.5, 2.0))
                arr[col_mask, c] *= gain
    arr[~valid] = 0.0
    return arr


def _scale_to_uint8(arr, lo, hi, valid_mask):
    span = float(hi - lo)
    if span <= 1e-6:
        span = 1.0
    scaled = np.clip((arr - float(lo)) / span, 0.0, 1.0) * 255.0
    out = scaled.astype(np.uint8)
    out[~valid_mask] = 0
    return out


def apply_photometric_correction(
    raw_2d,
    incidence_deg,
    emission_deg,
    method="lunar_lambert",
    lunar_lambert_L=0.7,
    destripe=False,
    apply_clahe=True,
    stretch_mode="enhanced",
):
    """
    Apply global photometric correction and produce matched raw/corrected uint8 previews.

    stretch_mode:
      - 'enhanced': global 1st-99th percentile stretch (plus optional CLAHE) for crisp visual inspection.
      - 'physical': shared ceiling anchored to the Lommel-Seeliger gain so relative brightness
                    differences across models remain directly visible.
    """
    raw_f = np.asarray(raw_2d, dtype=np.float32)
    valid_mask = np.isfinite(raw_f) & (raw_f > 0)
    raw_f = np.where(valid_mask, raw_f, 0.0)

    factor = compute_photometric_factor(incidence_deg, emission_deg, method, lunar_lambert_L)
    gain = 1.0 / factor

    if not np.any(valid_mask):
        zeros = np.zeros(raw_f.shape, dtype=np.uint8)
        return {
            "raw_u8": zeros,
            "corr_u8": zeros.copy(),
            "sift_u8": zeros.copy(),
            "valid_mask": valid_mask,
            "stats": {
                "method": method,
                "photometric_factor": round(factor, 5),
                "radiance_gain": round(gain, 4),
                "destriped": bool(destripe),
                "stretch_mode": stretch_mode,
                "valid_pixel_pct": 0.0,
                "raw_mean": 0.0,
                "corrected_mean": 0.0,
                "raw_p1": 0.0,
                "raw_p99": 0.0,
                "corrected_p1": 0.0,
                "corrected_p99": 0.0,
            },
        }

    work_f = destripe_pushbroom(raw_f) if destripe else raw_f
    corr_f = work_f * gain

    raw_valid = raw_f[valid_mask]
    corr_valid = corr_f[valid_mask]
    p1_raw, p99_raw = [float(x) for x in np.percentile(raw_valid, [1, 99])]
    p1_corr, p99_corr = [float(x) for x in np.percentile(corr_valid, [1, 99])]

    if stretch_mode == "physical":
        ls_gain = 1.0 / compute_photometric_factor(incidence_deg, emission_deg, "lommel_seeliger")
        max_phys = max(p99_raw * ls_gain, 1.0)
        raw_u8 = _scale_to_uint8(raw_f, 0.0, max_phys, valid_mask)
        corr_u8 = _scale_to_uint8(corr_f, 0.0, max_phys, valid_mask)
    else:
        raw_u8 = _scale_to_uint8(raw_f, p1_raw, p99_raw, valid_mask)
        corr_u8 = _scale_to_uint8(corr_f, p1_corr, p99_corr, valid_mask)
        if apply_clahe:
            clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
            corr_u8 = clahe.apply(corr_u8)
            corr_u8[~valid_mask] = 0

    # Dedicated high-contrast buffer for SIFT stability regardless of display stretch
    sift_u8 = _scale_to_uint8(corr_f, p1_corr, p99_corr, valid_mask)
    sift_u8 = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(sift_u8)
    sift_u8[~valid_mask] = 0

    valid_pct = 100.0 * float(np.count_nonzero(valid_mask)) / float(valid_mask.size)
    return {
        "raw_u8": raw_u8,
        "corr_u8": corr_u8,
        "sift_u8": sift_u8,
        "valid_mask": valid_mask,
        "stats": {
            "method": method,
            "photometric_factor": round(factor, 5),
            "radiance_gain": round(gain, 4),
            "destriped": bool(destripe),
            "stretch_mode": stretch_mode,
            "valid_pixel_pct": round(valid_pct, 2),
            "raw_mean": round(float(raw_valid.mean()), 2),
            "corrected_mean": round(float(corr_valid.mean()), 2),
            "raw_p1": round(p1_raw, 2),
            "raw_p99": round(p99_raw, 2),
            "corrected_p1": round(p1_corr, 2),
            "corrected_p99": round(p99_corr, 2),
        },
    }


def lunar_photometric_correction(image_array, incidence_deg, emission_deg, method="lunar_lambert"):
    """Backwards-compatible helper returning the corrected uint8 image."""
    res = apply_photometric_correction(
        image_array, incidence_deg, emission_deg, method=method, apply_clahe=False
    )
    return res["corr_u8"]
