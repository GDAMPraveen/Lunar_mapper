import numpy as np

# Standard IAU Lunar Radius in meters
R_MOON = 1737400.0


def normalize_lon(lon):
    return ((np.asarray(lon, dtype=np.float64) + 180.0) % 360.0) - 180.0


def _unwrap_corner_lons(corners):
    lons = [
        corners["upper_left_longitude"],
        corners["upper_right_longitude"],
        corners["lower_left_longitude"],
        corners["lower_right_longitude"],
    ]
    if max(lons) - min(lons) > 180.0:
        return [x + 360.0 if x < 0.0 else x for x in lons]
    return lons


def corners_pixel_to_latlon(pixel_x, pixel_y, img_width, img_height, corners):
    """Map pixel (x, y) to (lat, lon) via bilinear interpolation across the 4 PDS4 corners."""
    u = np.clip(np.asarray(pixel_x, dtype=np.float64) / float(max(img_width, 1)), 0.0, 1.0)
    v = np.clip(np.asarray(pixel_y, dtype=np.float64) / float(max(img_height, 1)), 0.0, 1.0)

    w_ul = (1.0 - v) * (1.0 - u)
    w_ur = (1.0 - v) * u
    w_ll = v * (1.0 - u)
    w_lr = v * u

    lat = (
        w_ul * corners["upper_left_latitude"]
        + w_ur * corners["upper_right_latitude"]
        + w_ll * corners["lower_left_latitude"]
        + w_lr * corners["lower_right_latitude"]
    )
    ul_lon, ur_lon, ll_lon, lr_lon = _unwrap_corner_lons(corners)
    lon = normalize_lon(w_ul * ul_lon + w_ur * ur_lon + w_ll * ll_lon + w_lr * lr_lon)

    if np.ndim(lat) == 0:
        return float(lat), float(lon)
    return lat, lon


def corners_bounding_box(corners):
    """Return axis-aligned bounding box (north, south, east, west) in [-180, 180] longitude."""
    lats = [
        corners["upper_left_latitude"],
        corners["upper_right_latitude"],
        corners["lower_left_latitude"],
        corners["lower_right_latitude"],
    ]
    lons_u = _unwrap_corner_lons(corners)
    return {
        "north": float(max(lats)),
        "south": float(min(lats)),
        "east": float(normalize_lon(max(lons_u))),
        "west": float(normalize_lon(min(lons_u))),
    }


def compute_bbox_overlap(source_bounds, target_bounds):
    """
    Compute fractional overlap between two geographic bounding boxes.
    Safely handles mixed [0, 360] vs [-180, 180] longitudes and prime/antimeridian crossings.
    Returns None if disjoint, otherwise normalized [0..1] fractions for both source and target.
    """
    s_n, s_s = float(source_bounds["north"]), float(source_bounds["south"])
    t_n, t_s = float(target_bounds["north"]), float(target_bounds["south"])
    if s_n <= s_s or t_n <= t_s:
        return None

    inter_n = min(s_n, t_n)
    inter_s = max(s_s, t_s)
    if inter_n <= inter_s:
        return None

    sw_raw, se_raw = float(source_bounds["west"]), float(source_bounds["east"])
    tw_raw, te_raw = float(target_bounds["west"]), float(target_bounds["east"])

    sw = sw_raw % 360.0
    sd = (se_raw - sw_raw) % 360.0
    if sd == 0.0 and se_raw != sw_raw:
        sd = 360.0
    if sd <= 0.0:
        return None

    tw = tw_raw % 360.0
    td = (te_raw - tw_raw) % 360.0
    if td == 0.0 and te_raw != tw_raw:
        td = 360.0
    if td <= 0.0:
        return None

    best = None
    for shift in (-360.0, 0.0, 360.0):
        b0, b1 = tw + shift, tw + shift + td
        iw = max(sw, b0)
        ie = min(sw + sd, b1)
        if ie > iw and (best is None or (ie - iw) > (best[1] - best[0])):
            best = (iw, ie, b0)

    if best is None:
        return None
    iw, ie, tw_s = best

    lat_frac = (inter_n - inter_s) / (t_n - t_s)
    lon_frac = (ie - iw) / td
    overlap_pct = float(np.clip(lat_frac * lon_frac * 100.0, 0.0, 100.0))

    return {
        "overlap_pct": round(overlap_pct, 2),
        "src_u0": float((iw - sw) / sd),
        "src_u1": float((ie - sw) / sd),
        "src_v0": float((s_n - inter_n) / (s_n - s_s)),
        "src_v1": float((s_n - inter_s) / (s_n - s_s)),
        "tgt_u0": float((iw - tw_s) / td),
        "tgt_u1": float((ie - tw_s) / td),
        "tgt_v0": float((t_n - inter_n) / (t_n - t_s)),
        "tgt_v1": float((t_n - inter_s) / (t_n - t_s)),
        "intersection": {
            "north": float(inter_n),
            "south": float(inter_s),
            "west": float(normalize_lon(iw)),
            "east": float(normalize_lon(ie)),
        },
    }


def compute_grid_resolution_m(bounds, rows, cols):
    """Estimate mean ground sampling distance (meters/pixel) for a geographic bounding box."""
    if rows <= 0 or cols <= 0:
        return None
    d_lat = abs(float(bounds["north"]) - float(bounds["south"]))
    d_lon = (float(bounds["east"]) - float(bounds["west"])) % 360.0
    if d_lon == 0.0 and bounds["east"] != bounds["west"]:
        d_lon = 360.0
    mean_lat = 0.5 * (float(bounds["north"]) + float(bounds["south"]))
    m_per_deg = (np.pi * R_MOON) / 180.0
    res_y = (d_lat * m_per_deg) / float(rows)
    res_x = (d_lon * m_per_deg * max(np.cos(np.radians(mean_lat)), 0.05)) / float(cols)
    return round(float(0.5 * (res_x + res_y)), 3)


def pixel_to_latlon(pixel_x, pixel_y, img_width, img_height, center_lat, center_lon, resolution_m):
    """Fallback nadir-pointing spherical projection when PDS4 corner coordinates are absent."""
    dx_pixels = np.asarray(pixel_x, dtype=np.float64) - (img_width / 2.0)
    dy_pixels = (img_height / 2.0) - np.asarray(pixel_y, dtype=np.float64)

    dx_meters = dx_pixels * resolution_m
    dy_meters = dy_pixels * resolution_m

    meters_per_degree = (np.pi * R_MOON) / 180.0
    target_lat = np.clip(center_lat + (dy_meters / meters_per_degree), -90.0, 90.0)
    convergence = np.clip(np.cos(np.radians(target_lat)), 1e-6, 1.0)
    target_lon = normalize_lon(center_lon + dx_meters / (meters_per_degree * convergence))

    if np.ndim(target_lat) == 0:
        return float(target_lat), float(target_lon)
    return target_lat, target_lon


def calculate_geodesic_distance(lat1, lon1, lat2, lon2):
    """Great-circle distance between two points on the lunar sphere (meters)."""
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2.0) ** 2
    a = np.clip(a, 0.0, 1.0)
    return R_MOON * 2.0 * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))
