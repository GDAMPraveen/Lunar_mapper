import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, label, uniform_filter

import manifold


def analyze_landing_sites(
    height_m,
    raw_2d,
    valid_mask,
    pixel_size_m,
    corners=None,
    meta_summary=None,
    safe_slope_deg=8.0,
    max_slope_deg=12.0,
    top_k=5,
    texture_u8=None,
):
    """
    Evaluate lunar landing-site suitability from a 2.5D elevation grid and optical image.
    Default slope thresholds follow Chandrayaan-3 Vikram lander limits (Safe <= 8°, Max <= 12°).
    """
    z = np.asarray(height_m, dtype=np.float32)
    img = np.asarray(raw_2d, dtype=np.float32)
    valid = np.asarray(valid_mask, dtype=bool) & np.isfinite(z) & np.isfinite(img)
    h, w = z.shape
    dx = float(max(pixel_size_m, 1e-3))

    safe_thr = float(np.clip(safe_slope_deg, 1.0, 30.0))
    max_thr = float(np.clip(max_slope_deg, safe_thr + 1.0, 45.0))
    top_k = int(np.clip(top_k, 1, 10))

    valid_count = int(np.count_nonzero(valid))
    if valid_count < 16:
        raise ValueError("Not enough valid pixels for landing-site analysis.")

    # Fill invalid pixels with medians before spatial filtering (avoids border artifacts)
    z_med = float(np.median(z[valid]))
    z_safe = np.where(valid, z, z_med)
    img_valid = img[valid]
    img_med = float(np.median(img_valid))
    img_safe = np.where(valid, img, img_med)

    # 1. Local slope (degrees)
    dz_r, dz_x = np.gradient(z_safe, dx)
    slope_deg = np.degrees(np.arctan(np.hypot(dz_x, dz_r))).astype(np.float32)
    slope_score = np.where(
        slope_deg <= safe_thr,
        1.0,
        np.where(
            slope_deg <= max_thr,
            1.0 - 0.6 * (slope_deg - safe_thr) / (max_thr - safe_thr),
            np.clip(0.4 * (1.0 - (slope_deg - max_thr) / 10.0), 0.0, 0.4),
        ),
    ).astype(np.float32)

    # 2. Roughness (local 5x5 elevation std + high-pass optical micro-texture)
    z_c = z_safe - z_med
    m1 = uniform_filter(z_c, size=5, mode="nearest")
    m2 = uniform_filter(z_c * z_c, size=5, mode="nearest")
    rough_m = np.sqrt(np.maximum(m2 - m1 * m1, 0.0)).astype(np.float32)
    rough_ref = max(0.35, 0.05 * dx)
    elev_rough_score = np.clip(1.0 - (rough_m / rough_ref) * 0.5, 0.0, 1.0)

    hp = np.abs(img_safe - gaussian_filter(img_safe, sigma=2.0, mode="nearest"))
    tex_ref = max(img_med * 0.15, 1.0)
    tex_rough_score = np.clip(1.0 - (hp / tex_ref) * 0.4, 0.0, 1.0)
    rough_score = (0.65 * elev_rough_score + 0.35 * tex_rough_score).astype(np.float32)

    # 3. Illumination / deep-shadow hazard
    shadow_thr = max(img_med * 0.28, 1.0)
    is_shadow = valid & (img <= shadow_thr)
    shadow_local = uniform_filter(is_shadow.astype(np.float32), size=5, mode="constant")
    illum_score = np.clip(1.0 - shadow_local * 1.5, 0.0, 1.0).astype(np.float32)

    # 4. Composite suitability score (0..100) and classification
    score = (100.0 * (0.55 * slope_score + 0.25 * rough_score + 0.20 * illum_score)).astype(np.float32)
    hazard_mask = valid & ((slope_deg > max_thr) | is_shadow | (score < 45.0))
    safe_mask = valid & (~hazard_mask) & (slope_deg <= safe_thr) & (score >= 70.0)
    marginal_mask = valid & (~hazard_mask) & (~safe_mask)

    # 5. Transparent BGRA hazard overlay (OpenCV channel order: B, G, R, A)
    hazard_bgra = np.zeros((h, w, 4), dtype=np.uint8)
    hazard_bgra[safe_mask] = (129, 185, 16, 130)      # Emerald green
    hazard_bgra[marginal_mask] = (11, 158, 245, 150)  # Amber
    hazard_bgra[hazard_mask] = (68, 68, 239, 175)     # Crimson

    # 6. Rank top-K spatially separated safe landing centers (inscribed clearance circle)
    padded_safe = np.pad(safe_mask, 1, mode="constant", constant_values=False)
    dist_px = distance_transform_edt(padded_safe)[1:-1, 1:-1]
    comp_map, num_comps = label(safe_mask)
    comp_areas = np.bincount(comp_map.ravel()) if num_comps > 0 else np.array([0])

    priority = score * np.sqrt(np.maximum(dist_px, 0.0))
    min_edge_px = max(3.0, min(h, w) * 0.05)
    avail = safe_mask & (dist_px >= min_edge_px)
    if not np.any(avail):
        avail = safe_mask & (dist_px >= 1.5)
    if not np.any(avail):
        avail = safe_mask.copy()

    min_sep = max(6, int(round(min(h, w) * 0.20)))
    yy, xx = np.ogrid[:h, :w]
    zones = []

    clat_fb = float((meta_summary or {}).get("center_latitude", 0.0))
    clon_fb = float((meta_summary or {}).get("center_longitude", 0.0))

    for rank in range(1, top_k + 1):
        if not np.any(avail):
            break
        masked_p = np.where(avail, priority, -1.0)
        flat_idx = int(np.argmax(masked_p))
        if masked_p.ravel()[flat_idx] <= 0.0:
            break
        ry, cx = divmod(flat_idx, w)
        rad_px = float(dist_px[ry, cx])
        rad_m = rad_px * dx
        safe_area_m2 = float(np.pi * rad_m * rad_m)
        comp_id = int(comp_map[ry, cx])
        comp_area_m2 = float(comp_areas[comp_id] * dx * dx) if comp_id > 0 else safe_area_m2

        eval_r = max(2.0, min(rad_px, 15.0))
        patch = ((yy - ry) ** 2 + (xx - cx) ** 2 <= eval_r * eval_r) & valid

        if corners is not None:
            lat, lon = manifold.corners_pixel_to_latlon(cx, ry, w, h, corners)
        else:
            lat, lon = manifold.pixel_to_latlon(cx, ry, w, h, clat_fb, clon_fb, dx)

        zones.append({
            "rank": rank,
            "name": f"Zone L-{rank}",
            "latitude": round(float(lat), 6),
            "longitude": round(float(lon), 6),
            "pixel_x": int(cx),
            "pixel_y": int(ry),
            "u": round(float(cx) / float(max(w - 1, 1)), 4),
            "v": round(float(ry) / float(max(h - 1, 1)), 4),
            "score": round(float(score[patch].mean()), 1),
            "safe_radius_m": round(rad_m, 2),
            "safe_area_m2": round(safe_area_m2, 1),
            "component_area_m2": round(comp_area_m2, 1),
            "mean_slope_deg": round(float(slope_deg[patch].mean()), 2),
            "max_slope_deg": round(float(slope_deg[patch].max()), 2),
            "mean_rough_m": round(float(rough_m[patch].mean()), 2),
            "elevation_m": round(float(z_safe[ry, cx]), 2),
            "shadow_pct": round(100.0 * float(np.mean(is_shadow[patch])), 1),
        })

        # Enforce spacing between candidate zones
        avail &= ((yy - ry) ** 2 + (xx - cx) ** 2) > (min_sep * min_sep)

    # 7. Blended BGR map with crisp numbered markers for the PDF report
    if texture_u8 is not None and texture_u8.size > 0:
        base_gray = texture_u8 if texture_u8.ndim == 2 else cv2.cvtColor(texture_u8, cv2.COLOR_BGR2GRAY)
    else:
        p1, p99 = np.percentile(img_valid, [1, 99])
        base_gray = np.clip((img_safe - p1) / max(p99 - p1, 1e-4), 0.0, 1.0)
        base_gray = (base_gray * 255.0).astype(np.uint8)

    scale = 512.0 / float(max(h, w, 1))
    rw, rh = max(120, int(round(w * scale))), max(120, int(round(h * scale)))
    base_rs = cv2.resize(base_gray, (rw, rh), interpolation=cv2.INTER_AREA)
    base_bgr = cv2.cvtColor(base_rs, cv2.COLOR_GRAY2BGR).astype(np.float32)

    haz_rs = cv2.resize(hazard_bgra, (rw, rh), interpolation=cv2.INTER_NEAREST)
    alpha = (haz_rs[:, :, 3:4].astype(np.float32) / 255.0) * 0.65
    blended = np.clip(base_bgr * (1.0 - alpha) + haz_rs[:, :, :3].astype(np.float32) * alpha, 0, 255).astype(np.uint8)

    for zitem in zones:
        mx = int(round(zitem["u"] * (rw - 1)))
        my = int(round(zitem["v"] * (rh - 1)))
        r_draw = max(6, min(40, int(round((zitem["safe_radius_m"] / dx) * (rw / float(w))))))
        cv2.circle(blended, (mx, my), r_draw, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.circle(blended, (mx, my), 9, (15, 23, 42), -1, cv2.LINE_AA)
        cv2.circle(blended, (mx, my), 9, (238, 211, 34), 2, cv2.LINE_AA)
        lbl = str(zitem["rank"])
        cv2.putText(blended, lbl, (mx - 4, my + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

    safe_pct = round(100.0 * float(np.count_nonzero(safe_mask)) / valid_count, 2)
    marginal_pct = round(100.0 * float(np.count_nonzero(marginal_mask)) / valid_count, 2)
    hazard_pct = round(max(0.0, 100.0 - safe_pct - marginal_pct), 2)
    shadow_pct = round(100.0 * float(np.count_nonzero(is_shadow)) / valid_count, 2)

    if safe_pct >= 50.0 and zones:
        verdict = "Favorable"
    elif safe_pct >= 15.0 and zones:
        verdict = "Selective"
    elif zones:
        verdict = "Constrained"
    else:
        verdict = "Unsuitable"

    summary = {
        "verdict": verdict,
        "safe_pct": safe_pct,
        "marginal_pct": marginal_pct,
        "hazard_pct": hazard_pct,
        "shadow_pct": shadow_pct,
        "mean_score": round(float(score[valid].mean()), 1),
        "best_score": zones[0]["score"] if zones else 0.0,
        "best_radius_m": zones[0]["safe_radius_m"] if zones else 0.0,
        "mean_rough_m": round(float(rough_m[valid].mean()), 2),
        "p95_rough_m": round(float(np.percentile(rough_m[valid], 95)), 2),
        "thresholds": {
            "safe_slope_deg": safe_thr,
            "max_slope_deg": max_thr,
            "rough_ref_m": round(rough_ref, 2),
        },
        "zones_found": len(zones),
    }

    return {
        "summary": summary,
        "zones": zones,
        "hazard_bgra": hazard_bgra,
        "hazard_report_bgr": blended,
    }
