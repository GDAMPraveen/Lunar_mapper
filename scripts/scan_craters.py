import json
import os
import sys
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

sys.path.insert(0, os.path.abspath("src"))
import ingestion
import manifold
import terrain

OUT_DIR = "samples"
PREVIEW_PATH = os.path.join("static", "outputs", "crater_winners.png")
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(os.path.dirname(PREVIEW_PATH), exist_ok=True)


def overlaps_box(r0, r1, c0, c1, box):
    if box is None:
        return False
    er0, er1, ec0, ec1 = box
    return not (r1 <= er0 or r0 >= er1 or c1 <= ec0 or c0 >= ec1)


def write_pds4_xml(path, *, instrument, resolution, incidence, azimuth, corners, data_type, lines, samples):
    xml_str = f"""<?xml version="1.0" encoding="UTF-8"?>
<Product_Observational>
  <Observation_Area>
    <Mission_Area>
      <Product_Parameters>
        <instrument_name>{instrument}</instrument_name>
        <pixel_resolution>{resolution}</pixel_resolution>
        <solar_incidence>{incidence}</solar_incidence>
        <sun_azimuth>{azimuth}</sun_azimuth>
        <emission_angle>0.0</emission_angle>
        <Refined_Corner_Coordinates>
          <upper_left_latitude>{corners['upper_left_latitude']}</upper_left_latitude>
          <upper_left_longitude>{corners['upper_left_longitude']}</upper_left_longitude>
          <upper_right_latitude>{corners['upper_right_latitude']}</upper_right_latitude>
          <upper_right_longitude>{corners['upper_right_longitude']}</upper_right_longitude>
          <lower_left_latitude>{corners['lower_left_latitude']}</lower_left_latitude>
          <lower_left_longitude>{corners['lower_left_longitude']}</lower_left_longitude>
          <lower_right_latitude>{corners['lower_right_latitude']}</lower_right_latitude>
          <lower_right_longitude>{corners['lower_right_longitude']}</lower_right_longitude>
        </Refined_Corner_Coordinates>
      </Product_Parameters>
    </Mission_Area>
  </Observation_Area>
  <File_Area_Observational>
    <Array_2D_Image>
      <offset>0</offset>
      <axes>2</axes>
      <Element_Array><data_type>{data_type}</data_type></Element_Array>
      <Axis_Array><axis_name>Line</axis_name><elements>{lines}</elements><sequence_number>1</sequence_number></Axis_Array>
      <Axis_Array><axis_name>Sample</axis_name><elements>{samples}</elements><sequence_number>2</sequence_number></Axis_Array>
    </Array_2D_Image>
  </File_Area_Observational>
</Product_Observational>
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(xml_str)


def chip_corners(parent_corners, rows, cols, r0, r1, c0, c1):
    def pt(c, r):
        lat, lon = manifold.corners_pixel_to_latlon(c, r, cols, rows, parent_corners)
        return round(float(lat), 6), round(float(lon), 6)

    ul_lat, ul_lon = pt(c0, r0)
    ur_lat, ur_lon = pt(c1, r0)
    ll_lat, ll_lon = pt(c0, r1)
    lr_lat, lr_lon = pt(c1, r1)
    return {
        "upper_left_latitude": ul_lat, "upper_left_longitude": ul_lon,
        "upper_right_latitude": ur_lat, "upper_right_longitude": ur_lon,
        "lower_left_latitude": ll_lat, "lower_left_longitude": ll_lon,
        "lower_right_latitude": lr_lat, "lower_right_longitude": lr_lon,
    }


def score_window(patch_f, ux, uy):
    nz_pct = 100.0 * np.count_nonzero(patch_f > 0) / patch_f.size
    if nz_pct < 99.8:
        return None
    p2, p50, p98 = np.percentile(patch_f, [2, 50, 98])
    span = float(p98 - p2)
    if span < 8.0:
        return None

    # Smooth to emphasize bold macro-relief (craters) over pixel noise
    macro = gaussian_filter(patch_f, sigma=5.0)
    h, w = macro.shape
    my, mx = h // 5, w // 5
    center = macro[my:h - my, mx:w - mx]
    border_mask = np.ones((h, w), dtype=bool)
    border_mask[my:h - my, mx:w - mx] = False
    border = macro[border_mask]

    # Crater signature: strong opposing shadow + bright wall in the center along sun direction
    cp2, cp50, cp98 = np.percentile(center, [2, 50, 98])
    dark_leg = max(0.0, float(cp50 - cp2))
    bright_leg = max(0.0, float(cp98 - cp50))
    balance = min(dark_leg, bright_leg) / max(dark_leg, bright_leg, 1e-3)

    gy, gx = np.gradient(macro)
    g_sun = ux * gx + uy * (-gy)
    g_neg = max(0.0, float(-np.percentile(g_sun[my:h - my, mx:w - mx], 3)))
    g_pos = max(0.0, float(np.percentile(g_sun[my:h - my, mx:w - mx], 97)))
    dipole = float(np.sqrt(g_neg * g_pos))

    c_std = float(center.std())
    b_std = max(float(border.std()), 1e-3)
    center_focus = float(np.clip(c_std / b_std, 0.5, 1.8))

    # Avoid saturated/clipped tiles
    sat_frac = float(np.mean(patch_f >= np.max(patch_f))) if patch_f.max() > 0 else 0.0
    if sat_frac > 0.05:
        return None

    # Normalize by median DN so darker/brighter latitudes compare fairly
    norm_span = float(cp98 - cp2) / max(float(p50), 10.0)
    return float(dipole * (0.4 + 0.6 * balance) * center_focus * (0.5 + norm_span))


def make_thumbnail(img_f, title_lines, size=360):
    valid = img_f[img_f > 0]
    p1, p99 = np.percentile(valid, [1, 99]) if valid.size else (0.0, 1.0)
    u8 = np.clip((img_f - p1) / max(p99 - p1, 1e-4), 0.0, 1.0)
    u8 = (u8 * 255.0).astype(np.uint8)
    u8 = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(u8)
    thumb = cv2.resize(u8, (size, size), interpolation=cv2.INTER_AREA)
    bgr = cv2.cvtColor(thumb, cv2.COLOR_GRAY2BGR)
    # Header bar
    cv2.rectangle(bgr, (0, 0), (size, 42), (15, 23, 42), -1)
    cv2.putText(bgr, title_lines[0], (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (34, 211, 238), 1, cv2.LINE_AA)
    cv2.putText(bgr, title_lines[1], (8, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (226, 232, 240), 1, cv2.LINE_AA)
    return bgr


def scan_sensor(cfg):
    print(f"\n=== Scanning {cfg['instrument']} ({cfg['bin']}) ===")
    meta = ingestion.parse_pds4_metadata(cfg["xml"])
    assert meta is not None and meta["corners"] is not None, f"Failed to parse {cfg['xml']}"
    mm = ingestion.open_isro_memmap(cfg["bin"], meta)
    try:
        rows, cols = meta["lines"], meta["samples"]
        ch, cw = cfg["chip_h"], cfg["chip_w"]
        step = cfg["scan_step"]
        az_deg = float(meta["solar_azimuth"] if meta["solar_azimuth"] is not None else 180.0)
        inc_deg = float(meta["incidence"])
        res_m = float(meta["pixel_resolution"])
        az_rad = np.radians(az_deg)
        ux, uy = float(np.sin(az_rad)), float(np.cos(az_rad))

        row_starts = np.linspace(0, rows - ch, cfg["n_rows"], dtype=int)
        col_starts = np.linspace(0, cols - cw, cfg["n_cols"], dtype=int)

        candidates = []
        for r0 in row_starts:
            r0 = int(r0)
            r1 = r0 + ch
            for c0 in col_starts:
                c0 = int(c0)
                c1 = c0 + cw
                if overlaps_box(r0, r1, c0, c1, cfg["exclude"]):
                    continue
                patch = np.asarray(mm[r0:r1:step, c0:c1:step], dtype=np.float32)
                sc = score_window(patch, ux, uy)
                if sc is not None:
                    candidates.append((sc, r0, c0))

        candidates.sort(key=lambda x: x[0], reverse=True)
        print(f"Scored {len(candidates)} valid windows (out of {len(row_starts) * len(col_starts)}).")

        # Keep top 8 spatially separated candidates
        top = []
        for sc, r0, c0 in candidates:
            if all(np.hypot(r0 - tr, c0 - tc) >= ch * 1.25 for _, tr, tc in top):
                top.append((sc, r0, c0))
            if len(top) >= 8:
                break

        # Validate top candidates with Mode A SfS relief
        verified = []
        for idx, (sc, r0, c0) in enumerate(top, start=1):
            sub_raw = np.asarray(mm[r0:r0 + ch, c0:c0 + cw], dtype=np.float32)
            sfs_in = cv2.resize(sub_raw, (128, 128), interpolation=cv2.INTER_AREA)
            sfs_px = res_m * (cw / 128.0)
            t_res = terrain.reconstruct_terrain(
                sfs_in, pixel_size_m=sfs_px, incidence_deg=inc_deg, azimuth_deg=az_deg, mode="sfs"
            )
            st = t_res["stats"]
            corr = st["shading_corr_final"] if st["shading_corr_final"] is not None else 0.0
            final_score = float(st["elevation_relief_m"]) * max(corr, 0.1) * float(sc) ** 0.25
            verified.append((final_score, r0, c0, st, sub_raw))
            print(
                f"  cand #{idx}: rows[{r0}:{r0+ch}] cols[{c0}:{c0+cw}] | "
                f"relief={st['elevation_relief_m']} m | slope_p95={st['slope_p95_deg']}° "
                f"| slope_max={st['slope_max_deg']}° | corr={corr:.3f}"
            )

        assert verified, f"No valid crater candidates found for {cfg['instrument']}"
        verified.sort(key=lambda x: x[0], reverse=True)

        # Save winner
        _, r0, c0, win_st, win_raw = verified[0]
        r1, c1 = r0 + ch, c0 + cw
        chip = np.ascontiguousarray(mm[r0:r1, c0:c1], dtype=meta["dtype"])
        out_bin = os.path.join(OUT_DIR, cfg["out_bin"])
        out_xml = os.path.join(OUT_DIR, cfg["out_xml"])
        chip.tofile(out_bin)

        sub_corners = chip_corners(meta["corners"], rows, cols, r0, r1, c0, c1)
        write_pds4_xml(
            out_xml,
            instrument=cfg["instrument"],
            resolution=res_m,
            incidence=inc_deg,
            azimuth=az_deg,
            corners=sub_corners,
            data_type=meta["pds_data_type"],
            lines=ch,
            samples=cw,
        )

        clat = 0.5 * (sub_corners["upper_left_latitude"] + sub_corners["lower_right_latitude"])
        clon = 0.5 * (sub_corners["upper_left_longitude"] + sub_corners["lower_right_longitude"])
        print(
            f"-> WINNER [{cfg['id']}]: rows[{r0}:{r1}] cols[{c0}:{c1}] | center=({clat:.4f}°N, {clon:.4f}°E) | "
            f"size={os.path.getsize(out_bin)/1e6:.2f} MB | relief={win_st['elevation_relief_m']} m | "
            f"slope_p95={win_st['slope_p95_deg']}° | slope_max={win_st['slope_max_deg']}°"
        )

        thumbs = [
            make_thumbnail(
                win_raw,
                [
                    f"{cfg['instrument']} #1 WINNER ({clat:.2f}N, {clon:.2f}E)",
                    f"Relief {win_st['elevation_relief_m']}m | MaxSlope {win_st['slope_max_deg']}deg | r={win_st['shading_corr_final']}",
                ],
            )
        ]
        if len(verified) > 1:
            _, rr0, rc0, rst, rraw = verified[1]
            thumbs.append(
                make_thumbnail(
                    rraw,
                    [
                        f"{cfg['instrument']} #2 Runner-Up (r={rr0}, c={rc0})",
                        f"Relief {rst['elevation_relief_m']}m | MaxSlope {rst['slope_max_deg']}deg | r={rst['shading_corr_final']}",
                    ],
                )
            )
        else:
            thumbs.append(np.zeros_like(thumbs[0]))

        entry = {
            "id": cfg["id"],
            "label": cfg["label"],
            "short_label": cfg["short_label"],
            "region": "Crater",
            "instrument": cfg["instrument"],
            "xml_file": cfg["out_xml"],
            "img_file": cfg["out_bin"],
            "resolution_m": res_m,
            "is_3d": False,
            "bands": 1,
            "source_bands": None,
        }
        return entry, np.hstack(thumbs)
    finally:
        ingestion.close_memmap(mm)


def main():
    configs = [
        {
            "id": "tmc2_crater",
            "label": "TMC-2 Crater Relief (5.41 m/px)",
            "short_label": "TMC-2 Crater",
            "instrument": "TMC-2",
            "xml": "data/reference/tmc2_metadata.xml",
            "bin": "data/reference/tmc2_image.img",
            "out_bin": "tmc2_crater_sample.img",
            "out_xml": "tmc2_crater_sample.xml",
            "chip_h": 1200,
            "chip_w": 1200,
            "scan_step": 4,
            "n_rows": 45,
            "n_cols": 3,
            "exclude": (6509, 7709, 2800, 4000),
        },
        {
            "id": "ohrc_crater",
            "label": "OHRC Crater Close-Up (0.26 m/px)",
            "short_label": "OHRC Crater",
            "instrument": "OHRC",
            "xml": "data/source/ohrc_metadata.xml",
            "bin": "data/source/ohrc_image.img",
            "out_bin": "ohrc_crater_sample.img",
            "out_xml": "ohrc_crater_sample.xml",
            "chip_h": 1500,
            "chip_w": 1500,
            "scan_step": 5,
            "n_rows": 32,
            "n_cols": 6,
            "exclude": (49846, 51346, 3153, 4653),
        },
    ]

    manifest_path = os.path.join(OUT_DIR, "manifest.json")
    manifest = json.load(open(manifest_path, "r", encoding="utf-8")) if os.path.exists(manifest_path) else []
    # Tag existing Mare Frigoris trio cleanly
    for item in manifest:
        if item["id"] in ("tmc2", "ohrc", "iirs"):
            item.setdefault("region", "Mare")
            item.setdefault("short_label", item["instrument"])

    by_id = {item["id"]: item for item in manifest}
    rows_img = []
    for cfg in configs:
        entry, row_thumb = scan_sensor(cfg)
        by_id[entry["id"]] = entry
        rows_img.append(row_thumb)

    ordered_ids = ["tmc2", "ohrc", "iirs", "tmc2_crater", "ohrc_crater"]
    updated = [by_id[k] for k in ordered_ids if k in by_id] + [v for k, v in by_id.items() if k not in ordered_ids]
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(updated, f, indent=2)

    cv2.imwrite(PREVIEW_PATH, np.vstack(rows_img))
    print(f"\nUpdated {manifest_path} ({len(updated)} presets).")
    print(f"Saved visual contact sheet -> {PREVIEW_PATH}")


if __name__ == "__main__":
    main()
