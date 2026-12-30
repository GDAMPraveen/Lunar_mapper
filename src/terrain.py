import os
import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter

import ingestion
import manifold

try:
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import Window
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False

try:
    import tifffile
    HAS_TIFFFILE = True
except ImportError:
    HAS_TIFFFILE = False

PIL_MODE_BPP = {
    "1": 1, "L": 1, "P": 1,
    "I;16": 2, "I;16L": 2, "I;16B": 2, "I;16S": 2, "I;16LS": 2, "I;16BS": 2,
    "I": 4, "F": 4, "RGB": 3, "RGBA": 4,
}


def _normalize_azimuth_deg(az):
    val = float(az)
    if not np.isfinite(val):
        return 180.0
    return val % 360.0


def lunar_lambert_reflectance(p, q, incidence_deg, azimuth_deg, L=0.7):
    """
    Evaluate nonlinear Lunar-Lambert reflectance for surface slopes:
      p = dz/dx (Eastward, m/m)
      q = dz/dy_north (Northward, m/m)
    Nadir viewing v = (0, 0, 1); azimuth_deg is clockwise from North.
    """
    i_rad = np.radians(float(np.clip(incidence_deg, 1.0, 88.0)))
    az_rad = np.radians(_normalize_azimuth_deg(azimuth_deg))
    sx = np.sin(i_rad) * np.sin(az_rad)
    sy = np.sin(i_rad) * np.cos(az_rad)
    sz = np.cos(i_rad)

    inv_norm = 1.0 / np.sqrt(1.0 + p * p + q * q)
    cos_i = (-p * sx - q * sy + sz) * inv_norm
    cos_e = inv_norm

    cos_i_pos = np.maximum(cos_i, 0.0)
    denom = np.maximum(cos_i_pos + cos_e, 1e-6)
    L_val = float(np.clip(L, 0.0, 1.0))
    return (L_val * (cos_i_pos / denom) + (1.0 - L_val) * cos_i_pos).astype(np.float32)


def _frankot_chellappa_neumann(dz_dx, dz_dr, lam=0.0):
    """
    Integrate pixel-grid gradients (dz/dx East, dz/dr South) into a 2D height field
    using mirror-padded FFT (enforces integrability + seam-free Neumann boundaries).
    """
    h, w = dz_dx.shape
    gx_top = np.concatenate([dz_dx, -dz_dx[:, ::-1]], axis=1)
    gx = np.concatenate([gx_top, gx_top[::-1, :]], axis=0)

    gr_top = np.concatenate([dz_dr, dz_dr[:, ::-1]], axis=1)
    gr = np.concatenate([gr_top, -gr_top[::-1, :]], axis=0)

    hp, wp = gx.shape
    wx = (2.0 * np.pi * np.fft.fftfreq(wp))[None, :]
    wr = (2.0 * np.pi * np.fft.fftfreq(hp))[:, None]

    denom = (wx * wx + wr * wr) + float(max(lam, 0.0))
    denom[0, 0] = 1.0

    Z = (-1j * wx * np.fft.fft2(gx) - 1j * wr * np.fft.fft2(gr)) / denom
    Z[0, 0] = 0.0
    z_pad = np.fft.ifft2(Z).real
    return z_pad[:h, :w].astype(np.float32)


def _normalized_gaussian(arr, mask, sigma):
    """Gaussian low-pass filter that ignores invalid/nodata pixels."""
    w = mask.astype(np.float32)
    num = gaussian_filter(arr * w, sigma=sigma, mode="nearest")
    den = gaussian_filter(w, sigma=sigma, mode="nearest")
    valid = den > 1e-4
    fallback = float(np.median(arr[mask])) if np.any(mask) else 1.0
    out = np.full_like(arr, fallback, dtype=np.float32)
    out[valid] = num[valid] / den[valid]
    return out


def _safe_pearson(a, b, mask):
    if np.count_nonzero(mask) < 16:
        return None
    av = a[mask].astype(np.float64)
    bv = b[mask].astype(np.float64)
    av -= av.mean()
    bv -= bv.mean()
    denom = np.linalg.norm(av) * np.linalg.norm(bv)
    if denom <= 1e-12:
        return None
    return round(float(np.dot(av, bv) / denom), 4)


def _clean_dtm_array(arr, nodata_val=None):
    arr = np.asarray(arr)
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    if arr.ndim != 2:
        raise ValueError(f"DTM must be a 2D array, got shape {arr.shape}.")
    out = arr.astype(np.float32, copy=True)
    bad = (~np.isfinite(out)) | (np.abs(out) > 1e6) | (out == -9999.0) | (out == -32768.0)
    if nodata_val is not None and np.isfinite(nodata_val):
        bad |= np.isclose(out, float(nodata_val), rtol=1e-5, atol=1e-5)
    out[bad] = np.nan
    return out


def _resize_masked(crop, dst_h, dst_w):
    """NaN-safe bilinear resize so nodata pixels do not bleed into valid terrain."""
    arr = np.asarray(crop, dtype=np.float32)
    valid = np.isfinite(arr).astype(np.float32)
    filled = np.where(valid > 0.0, arr, 0.0)
    num = cv2.resize(filled, (int(dst_w), int(dst_h)), interpolation=cv2.INTER_LINEAR)
    den = cv2.resize(valid, (int(dst_w), int(dst_h)), interpolation=cv2.INTER_LINEAR)
    out = np.full((int(dst_h), int(dst_w)), np.nan, dtype=np.float32)
    ok = den > 0.1
    out[ok] = num[ok] / den[ok]
    return out


def _place_crop_in_target(crop, overlap, target_h, target_w):
    """Place a cropped DTM patch into its exact sub-rectangle on the target mesh grid."""
    if overlap["overlap_pct"] >= 99.5:
        return _resize_masked(crop, target_h, target_w)
    out = np.full((int(target_h), int(target_w)), np.nan, dtype=np.float32)
    tx0 = max(0, min(target_w - 1, int(round(overlap["tgt_u0"] * target_w))))
    tx1 = max(tx0 + 1, min(target_w, int(round(overlap["tgt_u1"] * target_w))))
    ty0 = max(0, min(target_h - 1, int(round(overlap["tgt_v0"] * target_h))))
    ty1 = max(ty0 + 1, min(target_h, int(round(overlap["tgt_v1"] * target_h))))
    out[ty0:ty1, tx0:tx1] = _resize_masked(crop, ty1 - ty0, tx1 - tx0)
    return out


def _parse_geotiff_tags(tag_v2, width, height):
    """Extract geographic bounds and nodata value from standard GeoTIFF tags."""
    nodata_val = None
    if 42113 in tag_v2:
        raw_nd = tag_v2[42113]
        if isinstance(raw_nd, bytes):
            raw_nd = raw_nd.decode("ascii", errors="ignore")
        try:
            nodata_val = float(str(raw_nd).strip("\x00 \t\r\n"))
        except ValueError:
            pass

    model_type = None
    raster_type = 1  # 1 = PixelIsArea, 2 = PixelIsPoint
    if 34735 in tag_v2:
        gk = [int(x) for x in tag_v2[34735]]
        if len(gk) >= 4:
            nkeys = gk[3]
            for i in range(nkeys):
                base = 4 + i * 4
                if base + 3 >= len(gk):
                    break
                key_id, tag_loc, _cnt, val_off = gk[base:base + 4]
                if tag_loc == 0:
                    if key_id == 1024:
                        model_type = val_off
                    elif key_id == 1025:
                        raster_type = val_off

    if model_type == 1:
        raise ValueError(
            "Uploaded GeoTIFF uses a projected CRS (meters, not lat/lon degrees). "
            "Reproject it to geographic lon/lat (e.g. gdalwarp) or upload a PDS4 .img + .xml DTM."
        )
    if model_type == 3:
        raise ValueError("Uploaded GeoTIFF uses a geocentric CRS, which is not supported.")

    bounds = None
    south_up = False

    if 33550 in tag_v2 and 33922 in tag_v2:
        scales = [float(x) for x in tag_v2[33550]]
        ties = [float(x) for x in tag_v2[33922]]
        if len(scales) >= 2 and len(ties) >= 6 and scales[0] > 0 and scales[1] != 0:
            sx, sy = scales[0], abs(scales[1])
            ti, tj, _tk, tx, ty, _tz = ties[:6]
            x0 = tx - ti * sx
            y0 = ty + tj * sy
            if raster_type == 2:
                x0 -= 0.5 * sx
                y0 += 0.5 * sy
            x1 = x0 + width * sx
            y1 = y0 - height * sy
            bounds = {"west": x0, "east": x1, "north": y0, "south": y1}
    elif 34264 in tag_v2:
        m = [float(x) for x in tag_v2[34264]]
        if len(m) >= 16:
            a, b, _c, d, e, f, _g, h = m[:8]
            if abs(b) > 1e-9 or abs(e) > 1e-9:
                raise ValueError(
                    "Uploaded GeoTIFF is rotated (non-north-up affine transform). "
                    "Rectify it to north-up geographic coordinates before uploading."
                )
            x0, x1 = d, d + a * width
            y0, y1 = h, h + f * height
            south_up = f > 0
            bounds = {"west": min(x0, x1), "east": max(x0, x1), "north": max(y0, y1), "south": min(y0, y1)}

    if bounds is not None:
        if max(abs(bounds["north"]), abs(bounds["south"])) > 90.5 or max(abs(bounds["west"]), abs(bounds["east"])) > 360.5:
            raise ValueError(
                "Uploaded GeoTIFF coordinates exceed geographic lat/lon bounds (likely projected meters). "
                "Reproject to geographic lon/lat degrees or supply a PDS4 .img + .xml DTM."
            )

    return bounds, nodata_val, south_up


def _load_geotiff_for_footprint(filepath, target_bounds, target_h, target_w, max_decode_mb=150):
    warnings = []

    if HAS_RASTERIO:
        with rasterio.open(filepath) as src:
            if src.crs is not None and src.crs.is_projected:
                raise ValueError(
                    "Uploaded GeoTIFF uses a projected CRS (meters). "
                    "Reproject to geographic lon/lat degrees or upload a PDS4 .img + .xml DTM."
                )
            t = src.transform
            if abs(t.b) > 1e-9 or abs(t.d) > 1e-9:
                raise ValueError("Uploaded GeoTIFF is rotated; rectify to north-up geographic coordinates.")

            has_geo = (src.crs is not None) or (t != rasterio.Affine.identity())
            if not has_geo or target_bounds is None:
                arr = src.read(1, out_shape=(target_h, target_w), resampling=Resampling.bilinear)
                arr = _clean_dtm_array(arr, src.nodata)
                warnings.append(
                    "DTM has no georeference tags — assumed pre-cropped to match the active image footprint."
                )
                return arr, None, "unreferenced_assumed_matched", None, warnings

            b = src.bounds
            dtm_bounds = {"west": b.left, "east": b.right, "north": b.top, "south": b.bottom}
            overlap = manifold.compute_bbox_overlap(dtm_bounds, target_bounds)
            if overlap is None or overlap["overlap_pct"] < 5.0:
                pct = overlap["overlap_pct"] if overlap else 0.0
                raise ValueError(
                    f"Uploaded GeoTIFF DTM does not overlap the active image footprint ({pct:.1f}% overlap)."
                )

            c0 = max(0, int(np.floor(overlap["src_u0"] * src.width)))
            c1 = min(src.width, max(c0 + 1, int(np.ceil(overlap["src_u1"] * src.width))))
            r0 = max(0, int(np.floor(overlap["src_v0"] * src.height)))
            r1 = min(src.height, max(r0 + 1, int(np.ceil(overlap["src_v1"] * src.height))))
            if t.e > 0:  # south-up
                r0, r1 = src.height - r1, src.height - r0

            out_h = max(2, min(1024, r1 - r0))
            out_w = max(2, min(1024, c1 - c0))
            crop = src.read(1, window=Window(c0, r0, c1 - c0, r1 - r0), out_shape=(out_h, out_w), resampling=Resampling.bilinear)
            if t.e > 0:
                crop = np.flipud(crop)
            crop = _clean_dtm_array(crop, src.nodata)
            grid = _place_crop_in_target(crop, overlap, target_h, target_w)
            res_m = manifold.compute_grid_resolution_m(dtm_bounds, src.height, src.width)
            status = "auto_cropped_geotiff" if overlap["overlap_pct"] >= 95.0 else "partial_overlap_geotiff"
            if overlap["overlap_pct"] < 95.0:
                warnings.append(
                    f"DTM only covers {overlap['overlap_pct']:.1f}% of the active image; uncovered edges were filled."
                )
            return grid, res_m, status, overlap["overlap_pct"], warnings

    # Lightweight fallback (no rasterio): peek header first to guard against OOM
    dtm_bounds, nodata_val, south_up = None, None, False
    old_limit = Image.MAX_IMAGE_PIXELS
    try:
        Image.MAX_IMAGE_PIXELS = None
        with Image.open(filepath) as im:
            w, h = im.size
            bpp = PIL_MODE_BPP.get(im.mode, 4)
            est_mb = (w * h * max(bpp, 4)) / (1024.0 * 1024.0)
            if est_mb > max_decode_mb:
                raise ValueError(
                    f"GeoTIFF ({w}×{h}, ~{est_mb:.0f} MB in memory) exceeds the {max_decode_mb} MB decode limit. "
                    "Crop the DTM to your target region first (or install rasterio for windowed streaming)."
                )
            if hasattr(im, "tag_v2") and im.tag_v2:
                dtm_bounds, nodata_val, south_up = _parse_geotiff_tags(im.tag_v2, w, h)
    except ValueError:
        raise
    except Exception:
        pass
    finally:
        Image.MAX_IMAGE_PIXELS = old_limit

    arr = None
    if HAS_TIFFFILE:
        try:
            arr = tifffile.imread(filepath)
        except Exception:
            arr = None
    if arr is None:
        arr = cv2.imread(filepath, cv2.IMREAD_UNCHANGED)
    if arr is None:
        try:
            with Image.open(filepath) as im:
                arr = np.array(im)
        except Exception as exc:
            raise ValueError(
                f"Unable to decode GeoTIFF (may be compressed, tiled, or BigTIFF): {exc}. "
                "Install rasterio/tifffile or export as uncompressed float32 TIFF or .npy."
            )

    if arr.ndim == 3:
        arr = arr[:, :, 0]
    if arr.ndim != 2:
        raise ValueError(f"DTM must be a 2D array, got shape {arr.shape}.")

    h, w = arr.shape
    if dtm_bounds is None or target_bounds is None:
        clean = _clean_dtm_array(arr, nodata_val)
        grid = _resize_masked(clean, target_h, target_w)
        warnings.append(
            "DTM has no georeference tags — assumed pre-cropped to match the active image footprint."
        )
        return grid, None, "unreferenced_assumed_matched", None, warnings

    overlap = manifold.compute_bbox_overlap(dtm_bounds, target_bounds)
    if overlap is None or overlap["overlap_pct"] < 5.0:
        pct = overlap["overlap_pct"] if overlap else 0.0
        raise ValueError(
            f"Uploaded GeoTIFF DTM does not overlap the active image footprint ({pct:.1f}% overlap)."
        )

    c0 = max(0, int(np.floor(overlap["src_u0"] * w)))
    c1 = min(w, max(c0 + 1, int(np.ceil(overlap["src_u1"] * w))))
    r0 = max(0, int(np.floor(overlap["src_v0"] * h)))
    r1 = min(h, max(r0 + 1, int(np.ceil(overlap["src_v1"] * h))))
    if south_up:
        r0, r1 = h - r1, h - r0

    crop = _clean_dtm_array(arr[r0:r1, c0:c1], nodata_val)
    if south_up:
        crop = np.flipud(crop)
    grid = _place_crop_in_target(crop, overlap, target_h, target_w)
    res_m = manifold.compute_grid_resolution_m(dtm_bounds, h, w)
    status = "auto_cropped_geotiff" if overlap["overlap_pct"] >= 95.0 else "partial_overlap_geotiff"
    if overlap["overlap_pct"] < 95.0:
        warnings.append(
            f"DTM only covers {overlap['overlap_pct']:.1f}% of the active image; uncovered edges were filled."
        )
    return grid, res_m, status, overlap["overlap_pct"], warnings


def _load_pds4_dtm_for_footprint(filepath, dtm_meta, target_bounds, target_h, target_w):
    warnings = []
    mm = None
    try:
        mm = ingestion.open_isro_memmap(filepath, dtm_meta)
        view, _ = ingestion.extract_2d_view(mm, dtm_meta)
        h, w = view.shape
        res_m = float(dtm_meta["pixel_resolution"])

        if dtm_meta.get("corners") is not None:
            dtm_bounds = manifold.corners_bounding_box(dtm_meta["corners"])
            has_geo = True
        elif dtm_meta.get("georef_source") == "center_point":
            clat, clon = dtm_meta["center_latitude"], dtm_meta["center_longitude"]
            north, _ = manifold.pixel_to_latlon(w / 2.0, 0.0, w, h, clat, clon, res_m)
            south, _ = manifold.pixel_to_latlon(w / 2.0, h, w, h, clat, clon, res_m)
            _, east = manifold.pixel_to_latlon(w, h / 2.0, w, h, clat, clon, res_m)
            _, west = manifold.pixel_to_latlon(0.0, h / 2.0, w, h, clat, clon, res_m)
            dtm_bounds = {"north": north, "south": south, "east": east, "west": west}
            has_geo = True
        else:
            dtm_bounds = None
            has_geo = False

        if not has_geo or target_bounds is None:
            step_r = max(1, h // max(target_h, 256))
            step_c = max(1, w // max(target_w, 256))
            clean = _clean_dtm_array(np.array(view[::step_r, ::step_c], dtype=np.float32))
            grid = _resize_masked(clean, target_h, target_w)
            warnings.append("PDS4 DTM XML lacks coordinates — assumed pre-cropped to match active image.")
            return grid, res_m, "unreferenced_assumed_matched", None, warnings

        overlap = manifold.compute_bbox_overlap(dtm_bounds, target_bounds)
        if overlap is None or overlap["overlap_pct"] < 5.0:
            pct = overlap["overlap_pct"] if overlap else 0.0
            raise ValueError(
                f"Uploaded PDS4 DTM does not overlap the active image footprint ({pct:.1f}% overlap)."
            )

        c0 = max(0, int(np.floor(overlap["src_u0"] * w)))
        c1 = min(w, max(c0 + 1, int(np.ceil(overlap["src_u1"] * w))))
        r0 = max(0, int(np.floor(overlap["src_v0"] * h)))
        r1 = min(h, max(r0 + 1, int(np.ceil(overlap["src_v1"] * h))))

        sub_h, sub_w = r1 - r0, c1 - c0
        step_r = max(1, sub_h // max(target_h * 2, 512))
        step_c = max(1, sub_w // max(target_w * 2, 512))
        crop = _clean_dtm_array(np.array(view[r0:r1:step_r, c0:c1:step_c], dtype=np.float32))
        grid = _place_crop_in_target(crop, overlap, target_h, target_w)
        status = "auto_cropped_pds4" if overlap["overlap_pct"] >= 95.0 else "partial_overlap_pds4"
        if overlap["overlap_pct"] < 95.0:
            warnings.append(
                f"PDS4 DTM only covers {overlap['overlap_pct']:.1f}% of the active image; uncovered edges were filled."
            )
        return grid, res_m, status, overlap["overlap_pct"], warnings
    finally:
        ingestion.close_memmap(mm)


def load_dtm_for_footprint(
    filepath,
    target_bounds,
    target_h,
    target_w,
    dtm_xml_meta=None,
    max_decode_mb=150,
):
    """
    Load a DTM (.tif/.tiff, .npy, or PDS4 .img + .xml) aligned to the target optical footprint.
    Returns (grid_float32, inferred_res_m, alignment_status, overlap_pct, warnings).
    """
    if dtm_xml_meta is not None:
        return _load_pds4_dtm_for_footprint(filepath, dtm_xml_meta, target_bounds, target_h, target_w)

    ext = os.path.splitext(filepath)[1].lower()
    if ext == ".npy":
        try:
            arr = np.load(filepath, allow_pickle=False)
        except Exception as exc:
            raise ValueError(f"Failed to read .npy DTM: {exc}")
        clean = _clean_dtm_array(arr)
        grid = _resize_masked(clean, target_h, target_w)
        return grid, None, "unreferenced_assumed_matched", None, [
            "NumPy (.npy) DTM has no georeference metadata — assumed pre-cropped to match the active image."
        ]
    if ext in (".tif", ".tiff"):
        return _load_geotiff_for_footprint(filepath, target_bounds, target_h, target_w, max_decode_mb=max_decode_mb)

    raise ValueError(
        f"Unsupported DTM extension '{ext}'. Use GeoTIFF (.tif/.tiff), NumPy (.npy), or PDS4 .img + .xml."
    )


def load_dtm_file(filepath):
    """Backwards-compatible loader for a raw 2D .tif/.npy DTM without footprint cropping."""
    ext = os.path.splitext(filepath)[1].lower()
    if ext == ".npy":
        arr = np.load(filepath, allow_pickle=False)
    elif ext in (".tif", ".tiff"):
        arr = cv2.imread(filepath, cv2.IMREAD_UNCHANGED)
        if arr is None:
            with Image.open(filepath) as im:
                arr = np.array(im)
    else:
        raise ValueError(f"Unsupported DTM extension '{ext}'.")
    out = _clean_dtm_array(arr)
    if np.all(~np.isfinite(out)):
        raise ValueError("Uploaded DTM contains no valid finite elevation values.")
    return out


def _prepare_dtm_grid(dtm_arr, target_h, target_w):
    """Resize if needed and smoothly fill NaN gaps with nearest valid elevation (no flat cliffs)."""
    arr = np.asarray(dtm_arr, dtype=np.float32)
    if arr.shape != (int(target_h), int(target_w)):
        arr = _resize_masked(arr, target_h, target_w)
    else:
        arr = arr.copy()
    valid = np.isfinite(arr)
    if not np.any(valid):
        raise ValueError("DTM contains no valid finite elevation values in the overlapping region.")
    valid_pct = round(100.0 * float(np.count_nonzero(valid)) / float(arr.size), 2)
    if not np.all(valid):
        _, idx = distance_transform_edt(~valid, return_indices=True)
        arr = arr[tuple(idx)].astype(np.float32)
    return arr, valid_pct


def reconstruct_terrain(
    raw_2d,
    pixel_size_m,
    incidence_deg,
    azimuth_deg=180.0,
    L=0.7,
    dtm_2d=None,
    dtm_resolution_m=None,
    mode="auto",
    cutoff_px=None,
    sfs_weight=1.0,
    max_slope_deg=40.0,
):
    """
    Reconstruct a 2.5D lunar elevation grid.

    Modes:
      - 'auto':  'fused' (A+B) if dtm_2d is provided, else 'sfs' (A).
      - 'sfs':   Unconstrained regularized Shape-from-Shading (relative relief).
      - 'dtm':   Calibrated DTM only (no SfS refinement).
      - 'fused': DTM-constrained photoclinometry (metric DTM + high-frequency SfS).
    """
    img = np.asarray(raw_2d, dtype=np.float32)
    if img.ndim != 2 or min(img.shape) < 8:
        raise ValueError(f"Image is too small for 3D terrain reconstruction: {img.shape}.")
    h, w = img.shape
    dx = float(max(pixel_size_m, 1e-3))

    has_dtm = dtm_2d is not None
    mode = (mode or "auto").strip().lower()
    if mode == "auto":
        mode = "fused" if has_dtm else "sfs"
    if mode not in ("sfs", "dtm", "fused"):
        raise ValueError(f"Invalid terrain mode '{mode}'.")
    if mode in ("dtm", "fused") and not has_dtm:
        mode = "sfs"

    valid_img = np.isfinite(img) & (img > 0)
    if not np.any(valid_img):
        raise ValueError("Image has no valid non-zero pixels for terrain reconstruction.")

    img_clean = img.copy()
    med_i = float(np.median(img_clean[valid_img]))
    img_clean[~valid_img] = med_i

    z_dtm, dtm_valid_pct = _prepare_dtm_grid(dtm_2d, h, w) if has_dtm else (None, None)
    az_deg = _normalize_azimuth_deg(azimuth_deg)
    inc_deg = float(np.clip(incidence_deg, 1.0, 88.0))
    L_val = float(np.clip(L, 0.0, 1.0))

    sz = float(np.cos(np.radians(inc_deg)))
    si = float(max(np.sin(np.radians(inc_deg)), 0.08))
    R0 = L_val * (sz / (sz + 1.0)) + (1.0 - L_val) * sz
    dR_dg = L_val / ((sz + 1.0) ** 2) + (1.0 - L_val)
    K = max(dR_dg / max(R0, 1e-4), 1e-4)

    az_rad = np.radians(az_deg)
    ux = float(np.sin(az_rad))  # East
    uy = float(np.cos(az_rad))  # North

    if cutoff_px is not None and float(cutoff_px) > 0:
        lam_c = float(cutoff_px)
    elif has_dtm:
        if dtm_resolution_m is not None and float(dtm_resolution_m) > 0:
            lam_c = float(np.clip((2.0 * float(dtm_resolution_m)) / dx, 4.0, max(h, w) * 0.5))
        else:
            lam_c = float(max(8.0, min(h, w) / 8.0))
    else:
        lam_c = float(max(h, w) * 0.85)

    lam = (2.0 * np.pi / lam_c) ** 2
    max_slope = float(np.tan(np.radians(float(np.clip(max_slope_deg, 5.0, 65.0)))))
    alpha = float(np.clip(sfs_weight, 0.0, 2.0))

    shading_corr_dtm = None
    if mode == "dtm":
        z_final = z_dtm.copy()
        dz_r0, dz_x0 = np.gradient(z_dtm, dx)
        R_dtm = lunar_lambert_reflectance(dz_x0, -dz_r0, inc_deg, az_deg, L_val)
        shading_corr_dtm = _safe_pearson(img_clean, R_dtm, valid_img)
    else:
        if mode == "fused":
            dz_r0, dz_x0 = np.gradient(z_dtm, dx)
            R_base = lunar_lambert_reflectance(dz_x0, -dz_r0, inc_deg, az_deg, L_val)
            shading_corr_dtm = _safe_pearson(img_clean, R_base, valid_img)
            ratio = img_clean / np.maximum(R_base, 0.08)
            lit_mask = valid_img & (R_base > 0.12)
            if np.count_nonzero(lit_mask) < 32:
                lit_mask = valid_img
            albedo = _normalized_gaussian(ratio, lit_mask, sigma=max(16.0, lam_c * 1.5))
            albedo = np.maximum(albedo, 1e-4)
            delta = (img_clean - albedo * R_base) / (albedo * max(R0, 1e-4))
        else:
            albedo = _normalized_gaussian(img_clean, valid_img, sigma=max(24.0, min(h, w) * 0.35))
            albedo = np.maximum(albedo, 1e-4)
            delta = (img_clean - albedo) / albedo

        delta = np.clip(delta, -0.85, 0.85)
        delta[~valid_img] = 0.0

        slope_along = np.clip(-delta / (K * si), -max_slope, max_slope)
        p = slope_along * ux
        q = slope_along * uy

        dz_dx_px = (p * dx).astype(np.float32)
        dz_dr_px = (-q * dx).astype(np.float32)

        dz_sfs = _frankot_chellappa_neumann(dz_dx_px, dz_dr_px, lam=lam)
        if mode == "fused":
            z_final = (z_dtm + alpha * dz_sfs).astype(np.float32)
        else:
            z_final = (alpha * dz_sfs).astype(np.float32)
            z_final -= float(np.median(z_final[valid_img]))

    dz_rf, dz_xf = np.gradient(z_final, dx)
    p_f, q_f = dz_xf, -dz_rf
    slope_deg = np.degrees(np.arctan(np.sqrt(p_f * p_f + q_f * q_f)))
    hillshade = lunar_lambert_reflectance(p_f, q_f, inc_deg, az_deg, L_val)
    shading_corr_final = _safe_pearson(img_clean, hillshade, valid_img)

    zv = z_final[valid_img]
    sv = slope_deg[valid_img]
    z_min = float(zv.min())
    z_max = float(zv.max())

    dtm_rmse = None
    if has_dtm and z_dtm is not None:
        diff = (z_final - z_dtm)[valid_img]
        dtm_rmse = round(float(np.sqrt(np.mean(diff * diff))), 3)

    hs_hi = max(float(np.percentile(hillshade[valid_img], 99)), 1e-4)
    hs_u8 = np.clip(hillshade / hs_hi, 0.0, 1.0)
    hs_u8 = (hs_u8 * 255.0).astype(np.uint8)
    hs_u8[~valid_img] = 0

    mode_labels = {
        "sfs": "Estimated Relative Relief (SfS — Mode A)",
        "dtm": "Calibrated Metric DTM (Mode B)",
        "fused": "DTM-Constrained Photoclinometry (Mode A + B)",
    }

    return {
        "height_m": z_final,
        "hillshade_u8": hs_u8,
        "valid_mask": valid_img,
        "stats": {
            "mode": mode,
            "mode_label": mode_labels[mode],
            "is_calibrated_metric": bool(mode in ("dtm", "fused")),
            "grid_shape": [int(h), int(w)],
            "pixel_size_m": round(dx, 3),
            "incidence_deg": round(inc_deg, 3),
            "azimuth_deg": round(az_deg, 2),
            "cutoff_px": round(lam_c, 2),
            "cutoff_m": round(lam_c * dx, 2),
            "sfs_weight": round(alpha, 2),
            "elevation_min_m": round(z_min, 2),
            "elevation_max_m": round(z_max, 2),
            "elevation_relief_m": round(z_max - z_min, 2),
            "elevation_std_m": round(float(zv.std()), 2),
            "slope_mean_deg": round(float(sv.mean()), 2),
            "slope_p95_deg": round(float(np.percentile(sv, 95)), 2),
            "slope_max_deg": round(float(sv.max()), 2),
            "dtm_valid_pct": dtm_valid_pct,
            "dtm_residual_rmse_m": dtm_rmse,
            "shading_corr_dtm": shading_corr_dtm,
            "shading_corr_final": shading_corr_final,
        },
    }
