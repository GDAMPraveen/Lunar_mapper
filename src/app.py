import json
import os
import re
import shutil
import sys
import time
import uuid

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, send_file

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import ingestion
import manifold
import matcher
import physics
import landing
import report
import terrain

BASE_DIR = os.path.dirname(SRC_DIR)
STATIC_DIR = os.path.join(BASE_DIR, "static")
OUTPUT_DIR = os.path.join(STATIC_DIR, "outputs")
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
SAMPLES_DIR = os.path.join(BASE_DIR, "samples")
TEMPLATE_DIR = os.path.join(BASE_DIR, "templates")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)

MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "100"))
MAX_ZIP_UNCOMPRESSED_MB = int(os.environ.get("MAX_ZIP_UNCOMPRESSED_MB", str(MAX_UPLOAD_MB * 3)))
MAX_DTM_DECODE_MB = int(os.environ.get("MAX_DTM_DECODE_MB", "150"))
MAX_WEB_DIM = int(os.environ.get("MAX_WEB_DIM", "2048"))
OUTPUT_TTL_SECONDS = int(os.environ.get("OUTPUT_TTL_SECONDS", "1800"))
MAX_CACHED_OUTPUTS = int(os.environ.get("MAX_CACHED_OUTPUTS", "120"))

app = Flask(__name__, template_folder=TEMPLATE_DIR, static_folder=STATIC_DIR)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024


def _parse_bool(value, default=False):
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def _cleanup_old_outputs():
    now = time.time()
    try:
        entries = []
        for fname in os.listdir(OUTPUT_DIR):
            fpath = os.path.join(OUTPUT_DIR, fname)
            if os.path.isfile(fpath):
                mtime = os.path.getmtime(fpath)
                if (now - mtime) > OUTPUT_TTL_SECONDS:
                    os.remove(fpath)
                else:
                    entries.append((mtime, fpath))
        if len(entries) > MAX_CACHED_OUTPUTS:
            entries.sort(key=lambda x: x[0])
            for _, fpath in entries[: len(entries) - MAX_CACHED_OUTPUTS]:
                try:
                    os.remove(fpath)
                except OSError:
                    pass
    except OSError:
        pass


def _load_presets():
    manifest_path = os.path.join(SAMPLES_DIR, "manifest.json")
    if not os.path.exists(manifest_path):
        return []
    with open(manifest_path, "r", encoding="utf-8") as f:
        presets = json.load(f)
    for p in presets:
        dtm_name = p.get("dtm_file")
        p["has_dtm"] = bool(dtm_name and os.path.exists(os.path.join(SAMPLES_DIR, os.path.basename(dtm_name))))
    return presets


def _downsample_tiled(view_2d, max_dim=MAX_WEB_DIM, tile_size=2048):
    """Stream a 2D memmap view directly into a bounded float32 canvas without full-res allocation."""
    rows, cols = view_2d.shape
    scale = min(1.0, max_dim / float(max(cols, 1)), max_dim / float(max(rows, 1)))
    if scale >= 1.0:
        return np.array(view_2d, dtype=np.float32)

    out_h = max(1, int(round(rows * scale)))
    out_w = max(1, int(round(cols * scale)))
    canvas = np.zeros((out_h, out_w), dtype=np.float32)

    for y0 in range(0, rows, tile_size):
        y1 = min(y0 + tile_size, rows)
        oy0 = int(round(y0 * out_h / rows))
        oy1 = int(round(y1 * out_h / rows))
        if oy1 <= oy0:
            continue
        for x0 in range(0, cols, tile_size):
            x1 = min(x0 + tile_size, cols)
            ox0 = int(round(x0 * out_w / cols))
            ox1 = int(round(x1 * out_w / cols))
            if ox1 <= ox0:
                continue
            tile = np.array(view_2d[y0:y1, x0:x1], dtype=np.float32)
            resized = cv2.resize(tile, (ox1 - ox0, oy1 - oy0), interpolation=cv2.INTER_AREA)
            canvas[oy0:oy1, ox0:ox1] = resized
    return canvas


def _save_overlay_png(path, gray_u8, valid_mask):
    if not np.all(valid_mask):
        alpha = np.where(valid_mask, 255, 0).astype(np.uint8)
        bgra = cv2.merge([gray_u8, gray_u8, gray_u8, alpha])
        cv2.imwrite(path, bgra)
    else:
        cv2.imwrite(path, gray_u8)


def _get_param(name, default=None):
    if name in request.form:
        return request.form.get(name)
    if request.is_json:
        body = request.get_json(silent=True) or {}
        if name in body:
            return body.get(name)
    return default


def _compute_optical_bounds(meta):
    corners = meta.get("corners")
    if corners is not None:
        return manifold.corners_bounding_box(corners)
    res_m = meta["pixel_resolution"]
    clat, clon = meta["center_latitude"], meta["center_longitude"]
    cols, rows = meta["samples"], meta["lines"]
    north, _ = manifold.pixel_to_latlon(cols / 2.0, 0.0, cols, rows, clat, clon, res_m)
    south, _ = manifold.pixel_to_latlon(cols / 2.0, rows, cols, rows, clat, clon, res_m)
    _, east = manifold.pixel_to_latlon(cols, rows / 2.0, cols, rows, clat, clon, res_m)
    _, west = manifold.pixel_to_latlon(0.0, rows / 2.0, cols, rows, clat, clon, res_m)
    return {"north": north, "south": south, "east": east, "west": west}


def _resolve_incidence(meta, warnings):
    inc_param = _get_param("incidence_deg", None)
    if inc_param not in (None, ""):
        try:
            val = float(inc_param)
            if not (0.0 <= val <= 90.0):
                raise ValueError("Solar incidence must be between 0° and 90°.")
            return val, "user"
        except ValueError as exc:
            raise ValueError(str(exc))
    if meta.get("incidence_source") == "default":
        warnings.append(
            f"Solar incidence angle missing in XML — using {meta['incidence']:.1f}° default "
            "(override in Pipeline Parameters if known)."
        )
    return float(meta["incidence"]), meta.get("incidence_source", "pds4_xml")


def _resolve_optical_source(run_id, prefix=""):
    """
    Resolve an optical dataset from preset_id, uploaded PRADAN .zip, or .xml + .img/.qub.
    Returns dict(xml_path, img_path, preset, zip_dtm_path, zip_dtm_xml_path, upload_dir, warnings).
    """
    preset_id = _get_param("preset_id")
    if preset_id:
        presets = {p["id"]: p for p in _load_presets()}
        if preset_id not in presets:
            raise LookupError(f"Unknown preset_id '{preset_id}'.")
        preset = presets[preset_id]
        xml_path = os.path.join(SAMPLES_DIR, os.path.basename(preset["xml_file"]))
        img_path = os.path.join(SAMPLES_DIR, os.path.basename(preset["img_file"]))
        if not (os.path.exists(xml_path) and os.path.exists(img_path)):
            raise FileNotFoundError("Preset data files are missing on the server.")
        return {
            "xml_path": xml_path,
            "img_path": img_path,
            "preset": preset,
            "zip_dtm_path": None,
            "zip_dtm_xml_path": None,
            "upload_dir": None,
            "warnings": [],
        }

    zip_up = None
    if "zip_file" in request.files and request.files["zip_file"].filename:
        zip_up = request.files["zip_file"]
    elif "img_file" in request.files and request.files["img_file"].filename.lower().endswith(".zip"):
        zip_up = request.files["img_file"]

    if zip_up is not None:
        up_dir = os.path.join(UPLOAD_DIR, f"{prefix}{run_id}")
        os.makedirs(up_dir, exist_ok=True)
        zip_path = os.path.join(up_dir, "archive.zip")
        zip_up.save(zip_path)
        extracted = ingestion.safe_extract_pradan_zip(
            zip_path,
            os.path.join(up_dir, "unz"),
            max_uncompressed_bytes=MAX_ZIP_UNCOMPRESSED_MB * 1024 * 1024,
        )
        return {
            "xml_path": extracted["xml_path"],
            "img_path": extracted["img_path"],
            "preset": None,
            "zip_dtm_path": extracted["dtm_path"],
            "zip_dtm_xml_path": extracted["dtm_xml_path"],
            "upload_dir": up_dir,
            "warnings": list(extracted["warnings"]),
        }

    if "xml_file" not in request.files or "img_file" not in request.files:
        raise ValueError("Provide a preset_id, a PRADAN .zip archive, or both xml_file and img_file.")
    xml_file = request.files["xml_file"]
    img_file = request.files["img_file"]
    if not xml_file.filename or not img_file.filename:
        raise ValueError("Empty filename in upload.")

    up_dir = os.path.join(UPLOAD_DIR, f"{prefix}{run_id}")
    os.makedirs(up_dir, exist_ok=True)
    xml_path = os.path.join(up_dir, "metadata.xml")
    img_path = os.path.join(up_dir, "image.bin")
    xml_file.save(xml_path)
    img_file.save(img_path)
    return {
        "xml_path": xml_path,
        "img_path": img_path,
        "preset": None,
        "zip_dtm_path": None,
        "zip_dtm_xml_path": None,
        "upload_dir": up_dir,
        "warnings": [],
    }


@app.errorhandler(413)
def handle_too_large(_err):
    return jsonify({
        "error": f"Uploaded files exceed the {MAX_UPLOAD_MB} MB limit. "
                 "Use a built-in Chandrayaan-2 sample preset or upload a cropped PDS4 chip / ZIP."
    }), 413


@app.errorhandler(500)
def handle_server_error(err):
    return jsonify({"error": f"Internal processing error: {err}"}), 500


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/health")
def health():
    return jsonify({
        "status": "ok",
        "max_upload_mb": MAX_UPLOAD_MB,
        "max_zip_uncompressed_mb": MAX_ZIP_UNCOMPRESSED_MB,
        "max_dtm_decode_mb": MAX_DTM_DECODE_MB,
        "max_web_dim": MAX_WEB_DIM,
        "presets_available": len(_load_presets()),
        "capabilities": {
            "zip_upload": True,
            "dtm_auto_crop": True,
            "rasterio_available": terrain.HAS_RASTERIO,
            "tifffile_available": terrain.HAS_TIFFFILE,
        },
    })


@app.route("/api/presets")
def get_presets():
    return jsonify({"presets": _load_presets()})


@app.route("/api/process", methods=["POST"])
@app.route("/upload-pipeline", methods=["POST"])
def process_pipeline():
    t0 = time.perf_counter()
    _cleanup_old_outputs()

    method = str(_get_param("method", "lunar_lambert")).strip().lower()
    if method not in physics.PHOTOMETRIC_METHODS:
        return jsonify({"error": f"Invalid photometric method '{method}'."}), 400

    stretch_mode = str(_get_param("stretch_mode", "enhanced")).strip().lower()
    if stretch_mode not in ("enhanced", "physical"):
        stretch_mode = "enhanced"

    try:
        lunar_lambert_L = float(_get_param("lunar_lambert_L", 0.7))
    except (TypeError, ValueError):
        lunar_lambert_L = 0.7

    band_param = _get_param("band", None)
    band_idx_req = None
    if band_param not in (None, ""):
        try:
            band_idx_req = int(band_param)
        except (TypeError, ValueError):
            return jsonify({"error": "Band index must be an integer."}), 400

    apply_clahe = _parse_bool(_get_param("clahe"), default=True)
    run_sift = _parse_bool(_get_param("run_sift"), default=True)
    destripe_param = _get_param("destripe", None)

    run_id = uuid.uuid4().hex[:12]
    req_upload_dir = None
    mm = None

    try:
        src = _resolve_optical_source(run_id, prefix="p_")
        req_upload_dir = src["upload_dir"]
        warnings = src["warnings"]

        if src["zip_dtm_path"]:
            warnings.append(
                f"Archive also includes DTM '{os.path.basename(src['zip_dtm_path'])}' — "
                "click Build 3D Terrain Slab to fuse it automatically (Mode A + B)."
            )

        meta = ingestion.parse_pds4_metadata(src["xml_path"])
        if not meta:
            return jsonify({"error": "Failed to parse PDS4 metadata XML (missing valid Array_2D/3D header)."}), 400

        incidence_deg, incidence_source = _resolve_incidence(meta, warnings)
        if meta.get("resolution_source") == "default":
            warnings.append(
                f"Pixel resolution missing in XML — using {meta['pixel_resolution']} m/px fallback for {meta['instrument']}."
            )
        if meta.get("georef_source") == "default_origin":
            warnings.append("XML contains no lat/lon coordinates — placed at (0°, 0°) fallback.")

        mm = ingestion.open_isro_memmap(src["img_path"], meta)
        view_2d, resolved_band = ingestion.extract_2d_view(mm, meta, band_idx=band_idx_req)
        spectral_profile = ingestion.sample_spectral_profile(mm, meta) if meta["is_3d"] else None

        canvas_f = _downsample_tiled(view_2d, max_dim=MAX_WEB_DIM)
        canvas_h, canvas_w = canvas_f.shape
        if canvas_h < meta["lines"] or canvas_w < meta["samples"]:
            warnings.append(
                f"Downscaled from {meta['lines']}×{meta['samples']} to {canvas_h}×{canvas_w} for web display."
            )

        default_destripe = meta["instrument"].upper() == "IIRS"
        destripe = _parse_bool(destripe_param, default=default_destripe)

        phot = physics.apply_photometric_correction(
            canvas_f,
            incidence_deg,
            meta["emission"],
            method=method,
            lunar_lambert_L=lunar_lambert_L,
            destripe=destripe,
            apply_clahe=apply_clahe,
            stretch_mode=stretch_mode,
        )

        corr_name = f"{run_id}_corrected.png"
        raw_name = f"{run_id}_raw.png"
        _save_overlay_png(os.path.join(OUTPUT_DIR, corr_name), phot["corr_u8"], phot["valid_mask"])
        _save_overlay_png(os.path.join(OUTPUT_DIR, raw_name), phot["raw_u8"], phot["valid_mask"])

        bounds = _compute_optical_bounds(meta)
        corners = meta["corners"]

        features = []
        verification = None
        if run_sift and phot["stats"]["valid_pixel_pct"] > 1.0:
            verification = matcher.run_synthetic_verification(
                phot["sift_u8"], valid_mask=phot["valid_mask"], angle_deg=5.0, scale=1.1
            )
            pts = verification.pop("sample_points", [])
            for idx, pt in enumerate(pts, start=1):
                if corners is not None:
                    lat, lon = manifold.corners_pixel_to_latlon(pt["x"], pt["y"], canvas_w, canvas_h, corners)
                else:
                    scale_x = meta["samples"] / float(canvas_w)
                    scale_y = meta["lines"] / float(canvas_h)
                    lat, lon = manifold.pixel_to_latlon(
                        pt["x"] * scale_x,
                        pt["y"] * scale_y,
                        meta["samples"],
                        meta["lines"],
                        meta["center_latitude"],
                        meta["center_longitude"],
                        meta["pixel_resolution"],
                    )
                features.append({
                    "name": f"Tie Point #{idx}",
                    "latitude": round(lat, 6),
                    "longitude": round(lon, 6),
                    "descriptor_distance": pt["distance"],
                    "inliers": verification["inliers"],
                })

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        source_bands = meta.get("source_bands")
        band_info = None
        if meta["is_3d"]:
            band_info = {
                "selected_band": resolved_band,
                "total_bands": meta["bands"],
                "source_band_index": int(source_bands[resolved_band]) if source_bands and resolved_band < len(source_bands) else resolved_band,
                "source_bands": source_bands,
                "spectral_profile": spectral_profile,
            }

        try:
            with open(os.path.join(OUTPUT_DIR, f"{run_id}_process.json"), "w", encoding="utf-8") as pf:
                json.dump({
                    "verification": verification,
                    "band_info": band_info,
                    "warnings": warnings,
                    "telemetry": {
                        "photometry": phot["stats"],
                        "incidence_deg": round(incidence_deg, 3),
                        "incidence_source": incidence_source,
                        "processing_time_ms": elapsed_ms,
                    },
                }, pf)
        except OSError:
            pass

        return jsonify({
            "run_id": run_id,
            "map_overlay_url": f"/static/outputs/{corr_name}",
            "raw_overlay_url": f"/static/outputs/{raw_name}",
            "bounds": bounds,
            "corners": corners,
            "features": features,
            "verification": verification,
            "band_info": band_info,
            "warnings": warnings,
            "telemetry": {
                "instrument": meta["instrument"],
                "is_3d": meta["is_3d"],
                "original_shape": [meta["lines"], meta["samples"]],
                "rendered_shape": [canvas_h, canvas_w],
                "pds_data_type": meta["pds_data_type"],
                "pixel_resolution_m": meta["pixel_resolution"],
                "incidence_deg": round(incidence_deg, 3),
                "incidence_source": incidence_source,
                "emission_deg": round(meta["emission"], 3),
                "solar_azimuth_deg": round(meta["solar_azimuth"], 2) if meta.get("solar_azimuth") is not None else None,
                "corner_source": meta["corner_source"],
                "georef_source": meta["georef_source"],
                "processing_time_ms": elapsed_ms,
                "photometry": phot["stats"],
            },
        })
    except LookupError as exc:
        return jsonify({"error": str(exc)}), 404
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 500
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    finally:
        ingestion.close_memmap(mm)
        if req_upload_dir and os.path.exists(req_upload_dir):
            shutil.rmtree(req_upload_dir, ignore_errors=True)


@app.route("/api/terrain", methods=["POST"])
def build_terrain():
    """
    Generate a 2.5D elevation mesh (float32 binary heightmap + draped texture)
    using Mode A (SfS), Mode B (DTM), or Mode A+B (DTM-constrained photoclinometry).
    Automatically crops georeferenced GeoTIFF / PDS4 DTMs to the active optical footprint.
    """
    t0 = time.perf_counter()
    _cleanup_old_outputs()

    mode = str(_get_param("mode", "auto")).strip().lower()
    method = str(_get_param("method", "lunar_lambert")).strip().lower()
    if method not in physics.PHOTOMETRIC_METHODS:
        method = "lunar_lambert"

    try:
        grid_size = int(np.clip(int(_get_param("grid_size", 256)), 64, 384))
    except (TypeError, ValueError):
        grid_size = 256

    try:
        lunar_lambert_L = float(_get_param("lunar_lambert_L", 0.7))
    except (TypeError, ValueError):
        lunar_lambert_L = 0.7

    try:
        sfs_weight = float(_get_param("sfs_weight", 1.0))
    except (TypeError, ValueError):
        sfs_weight = 1.0

    az_param = _get_param("azimuth_deg", None)
    cutoff_param = _get_param("cutoff_px", None)
    dtm_res_param = _get_param("dtm_resolution_m", None)
    band_param = _get_param("band", None)
    destripe_param = _get_param("destripe", None)

    band_idx_req = None
    if band_param not in (None, ""):
        try:
            band_idx_req = int(band_param)
        except (TypeError, ValueError):
            return jsonify({"error": "Band index must be an integer."}), 400

    run_id = uuid.uuid4().hex[:12]
    req_upload_dir = None
    mm = None

    try:
        src = _resolve_optical_source(run_id, prefix="t_")
        req_upload_dir = src["upload_dir"]
        warnings = src["warnings"]

        meta = ingestion.parse_pds4_metadata(src["xml_path"])
        if not meta:
            return jsonify({"error": "Failed to parse PDS4 metadata XML."}), 400

        incidence_deg, incidence_source = _resolve_incidence(meta, warnings)
        mm = ingestion.open_isro_memmap(src["img_path"], meta)
        view_2d, _ = ingestion.extract_2d_view(mm, meta, band_idx=band_idx_req)
        orig_h, orig_w = view_2d.shape

        mesh_raw = _downsample_tiled(view_2d, max_dim=grid_size)
        mh, mw = mesh_raw.shape
        scale_factor = float(orig_w) / float(max(mw, 1))
        mesh_pixel_m = float(meta["pixel_resolution"]) * scale_factor

        default_destripe = meta["instrument"].upper() == "IIRS"
        destripe = _parse_bool(destripe_param, default=default_destripe)
        if destripe:
            mesh_raw = physics.destripe_pushbroom(mesh_raw)

        # Resolve optional DTM: explicit upload > ZIP archive DTM > bundled preset DTM
        dtm_path = None
        dtm_xml_meta = None
        dtm_source = None
        dtm_res_m = None
        if dtm_res_param not in (None, ""):
            try:
                val = float(dtm_res_param)
                if val > 0:
                    dtm_res_m = val
            except (TypeError, ValueError):
                pass

        if "dtm_file" in request.files and request.files["dtm_file"].filename:
            if req_upload_dir is None:
                req_upload_dir = os.path.join(UPLOAD_DIR, f"t_{run_id}")
                os.makedirs(req_upload_dir, exist_ok=True)
            dtm_up = request.files["dtm_file"]
            ext = os.path.splitext(dtm_up.filename)[1].lower()
            dtm_path = os.path.join(req_upload_dir, f"dtm{ext or '.bin'}")
            dtm_up.save(dtm_path)
            dtm_source = "upload"
            if "dtm_xml_file" in request.files and request.files["dtm_xml_file"].filename:
                dxml_path = os.path.join(req_upload_dir, "dtm.xml")
                request.files["dtm_xml_file"].save(dxml_path)
                dtm_xml_meta = ingestion.parse_pds4_metadata(dxml_path)
                if not dtm_xml_meta or dtm_xml_meta["is_3d"]:
                    return jsonify({"error": "DTM XML must describe a valid 2D array."}), 400
        elif src["zip_dtm_path"]:
            dtm_path = src["zip_dtm_path"]
            dtm_source = "zip_archive"
            if src["zip_dtm_xml_path"]:
                dtm_xml_meta = ingestion.parse_pds4_metadata(src["zip_dtm_xml_path"])
        elif src["preset"] and src["preset"].get("dtm_file"):
            cand = os.path.join(SAMPLES_DIR, os.path.basename(src["preset"]["dtm_file"]))
            if os.path.exists(cand):
                dtm_path = cand
                dtm_source = "preset"
                if dtm_res_m is None and src["preset"].get("dtm_resolution_m"):
                    dtm_res_m = float(src["preset"]["dtm_resolution_m"])
                if src["preset"].get("dtm_xml_file"):
                    dxml_cand = os.path.join(SAMPLES_DIR, os.path.basename(src["preset"]["dtm_xml_file"]))
                    if os.path.exists(dxml_cand):
                        dtm_xml_meta = ingestion.parse_pds4_metadata(dxml_cand)

        dtm_2d = None
        dtm_alignment = None
        dtm_overlap_pct = None
        if dtm_path is not None:
            target_bounds = _compute_optical_bounds(meta) if meta.get("georef_source") != "default_origin" else None
            if target_bounds is None:
                warnings.append("Optical XML lacks coordinates — skipping DTM geographic overlap check.")
            dtm_2d, inferred_res, dtm_alignment, dtm_overlap_pct, dtm_warns = terrain.load_dtm_for_footprint(
                dtm_path,
                target_bounds=target_bounds,
                target_h=mh,
                target_w=mw,
                dtm_xml_meta=dtm_xml_meta,
                max_decode_mb=MAX_DTM_DECODE_MB,
            )
            warnings.extend(dtm_warns)
            if dtm_res_m is None and inferred_res is not None:
                dtm_res_m = inferred_res
        elif mode in ("dtm", "fused"):
            warnings.append(f"Requested '{mode}' mode without a DTM — fell back to Mode A (SfS).")

        azimuth_source = "default_south"
        if az_param not in (None, ""):
            azimuth_deg = float(az_param)
            azimuth_source = "user"
        elif meta.get("solar_azimuth") is not None:
            azimuth_deg = float(meta["solar_azimuth"])
            azimuth_source = "pds4_xml"
        else:
            azimuth_deg = 180.0
            warnings.append("Solar azimuth missing in XML — using 180° (South) default.")

        cutoff_px = None
        if cutoff_param not in (None, ""):
            cutoff_px = float(cutoff_param)

        res = terrain.reconstruct_terrain(
            mesh_raw,
            pixel_size_m=mesh_pixel_m,
            incidence_deg=incidence_deg,
            azimuth_deg=azimuth_deg,
            L=lunar_lambert_L,
            dtm_2d=dtm_2d,
            dtm_resolution_m=dtm_res_m,
            mode=mode,
            cutoff_px=cutoff_px,
            sfs_weight=sfs_weight,
        )

        height_name = f"{run_id}_height.f32"
        np.ascontiguousarray(res["height_m"], dtype="<f4").tofile(os.path.join(OUTPUT_DIR, height_name))

        tex_f = _downsample_tiled(view_2d, max_dim=1024)
        phot = physics.apply_photometric_correction(
            tex_f,
            incidence_deg,
            meta["emission"],
            method=method,
            lunar_lambert_L=lunar_lambert_L,
            destripe=destripe,
            apply_clahe=True,
            stretch_mode="enhanced",
        )
        tex_name = f"{run_id}_terrain_tex.png"
        cv2.imwrite(os.path.join(OUTPUT_DIR, tex_name), phot["corr_u8"])

        hs_name = f"{run_id}_hillshade.png"
        cv2.imwrite(os.path.join(OUTPUT_DIR, hs_name), res["hillshade_u8"])

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        stats = res["stats"]
        stats["incidence_source"] = incidence_source
        stats["azimuth_source"] = azimuth_source
        stats["dtm_source"] = dtm_source
        stats["dtm_resolution_m"] = round(float(dtm_res_m), 2) if dtm_res_m is not None else None
        stats["dtm_alignment"] = dtm_alignment
        stats["dtm_overlap_pct"] = dtm_overlap_pct
        stats["instrument"] = meta["instrument"]
        stats["processing_time_ms"] = elapsed_ms

        raw_mesh_name = f"{run_id}_raw.f32"
        np.ascontiguousarray(mesh_raw, dtype="<f4").tofile(os.path.join(OUTPUT_DIR, raw_mesh_name))
        opt_bounds = _compute_optical_bounds(meta)
        terrain_state = {
            "run_id": run_id,
            "width": mw,
            "height": mh,
            "pixel_size_m": round(mesh_pixel_m, 4),
            "physical_width_m": round(mw * mesh_pixel_m, 2),
            "physical_height_m": round(mh * mesh_pixel_m, 2),
            "bounds": opt_bounds,
            "corners": meta.get("corners"),
            "stats": stats,
            "warnings": warnings,
            "meta_summary": {
                "instrument": meta["instrument"],
                "is_3d": meta["is_3d"],
                "pixel_resolution": meta["pixel_resolution"],
                "pds_data_type": meta["pds_data_type"],
                "original_shape": [meta["lines"], meta["samples"]],
                "center_latitude": meta["center_latitude"],
                "center_longitude": meta["center_longitude"],
                "georef_source": meta.get("georef_source"),
            },
            "files": {
                "height": height_name,
                "raw": raw_mesh_name,
                "texture": tex_name,
                "hillshade": hs_name,
            },
        }
        with open(os.path.join(OUTPUT_DIR, f"{run_id}_state.json"), "w", encoding="utf-8") as sf:
            json.dump(terrain_state, sf)

        return jsonify({
            "run_id": run_id,
            "height_url": f"/static/outputs/{height_name}",
            "texture_url": f"/static/outputs/{tex_name}",
            "hillshade_url": f"/static/outputs/{hs_name}",
            "width": mw,
            "height": mh,
            "physical_width_m": round(mw * mesh_pixel_m, 2),
            "physical_height_m": round(mh * mesh_pixel_m, 2),
            "warnings": warnings,
            "stats": stats,
        })
    except LookupError as exc:
        return jsonify({"error": str(exc)}), 404
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 500
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    finally:
        ingestion.close_memmap(mm)
        if req_upload_dir and os.path.exists(req_upload_dir):
            shutil.rmtree(req_upload_dir, ignore_errors=True)



def _valid_run_id(rid):
    return bool(rid and re.fullmatch(r"[0-9a-f]{12}", str(rid)))


def _read_json_output(filename):
    path = os.path.join(OUTPUT_DIR, filename)
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@app.route("/api/landing", methods=["POST"])
def analyze_landing():
    """Run safe landing-site analysis on a cached terrain_run_id or fresh preset/upload."""
    t0 = time.perf_counter()
    _cleanup_old_outputs()

    terrain_run_id = _get_param("terrain_run_id")
    if terrain_run_id:
        if not _valid_run_id(terrain_run_id):
            return jsonify({"error": "Invalid terrain_run_id format."}), 400
    else:
        resp = build_terrain()
        if isinstance(resp, tuple):
            return resp
        if resp.status_code != 200:
            return resp
        terrain_run_id = resp.get_json()["run_id"]

    state = _read_json_output(f"{terrain_run_id}_state.json")
    if not state:
        return jsonify({"error": "Cached terrain data expired. Click Build 3D Terrain Slab again."}), 404

    files = state["files"]
    h_path = os.path.join(OUTPUT_DIR, files["height"])
    r_path = os.path.join(OUTPUT_DIR, files["raw"])
    tex_path = os.path.join(OUTPUT_DIR, files["texture"])
    if not (os.path.exists(h_path) and os.path.exists(r_path)):
        return jsonify({"error": "Cached elevation binaries expired. Rebuild 3D terrain first."}), 404

    try:
        safe_slope = float(_get_param("safe_slope_deg", 8.0))
        max_slope = float(_get_param("max_slope_deg", 12.0))
        top_k = int(_get_param("top_k", 5))
    except (TypeError, ValueError):
        return jsonify({"error": "Slope thresholds and top_k must be numeric."}), 400

    mw, mh = int(state["width"]), int(state["height"])
    height_m = np.fromfile(h_path, dtype="<f4").reshape((mh, mw))
    raw_2d = np.fromfile(r_path, dtype="<f4").reshape((mh, mw))
    valid_mask = np.isfinite(raw_2d) & (raw_2d > 0)
    tex_u8 = cv2.imread(tex_path, cv2.IMREAD_GRAYSCALE) if os.path.exists(tex_path) else None

    try:
        res = landing.analyze_landing_sites(
            height_m,
            raw_2d,
            valid_mask,
            pixel_size_m=float(state["pixel_size_m"]),
            corners=state.get("corners"),
            meta_summary=state.get("meta_summary"),
            safe_slope_deg=safe_slope,
            max_slope_deg=max_slope,
            top_k=top_k,
            texture_u8=tex_u8,
        )
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    l_id = uuid.uuid4().hex[:12]
    haz_name = f"{l_id}_hazard.png"
    haz_rep_name = f"{l_id}_hazard_report.png"
    cv2.imwrite(os.path.join(OUTPUT_DIR, haz_name), res["hazard_bgra"])
    cv2.imwrite(os.path.join(OUTPUT_DIR, haz_rep_name), res["hazard_report_bgr"])

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    payload = {
        "landing_run_id": l_id,
        "terrain_run_id": terrain_run_id,
        "hazard_overlay_url": f"/static/outputs/{haz_name}",
        "hazard_report_url": f"/static/outputs/{haz_rep_name}",
        "bounds": state.get("bounds"),
        "is_calibrated_metric": bool(state["stats"].get("is_calibrated_metric")),
        "mode_label": state["stats"].get("mode_label"),
        "summary": res["summary"],
        "zones": res["zones"],
        "processing_time_ms": elapsed_ms,
    }
    with open(os.path.join(OUTPUT_DIR, f"{l_id}_landing.json"), "w", encoding="utf-8") as lf:
        json.dump(payload, lf)

    return jsonify(payload)


@app.route("/api/report", methods=["POST"])
def download_report():
    """Generate and stream a downloadable PDF landing-site assessment report."""
    _cleanup_old_outputs()

    landing_run_id = _get_param("landing_run_id")
    process_run_id = _get_param("process_run_id")

    if landing_run_id:
        if not _valid_run_id(landing_run_id):
            return jsonify({"error": "Invalid landing_run_id format."}), 400
    else:
        resp = analyze_landing()
        if isinstance(resp, tuple):
            return resp
        if resp.status_code != 200:
            return resp
        landing_run_id = resp.get_json()["landing_run_id"]

    l_data = _read_json_output(f"{landing_run_id}_landing.json")
    if not l_data:
        return jsonify({"error": "Cached landing analysis expired. Run Analyze Landing Sites again."}), 404

    t_id = l_data["terrain_run_id"]
    state = _read_json_output(f"{t_id}_state.json")
    if not state:
        return jsonify({"error": "Cached terrain state expired. Rebuild 3D terrain first."}), 404

    process_info = None
    if process_run_id and _valid_run_id(process_run_id):
        process_info = _read_json_output(f"{process_run_id}_process.json")

    files = state["files"]
    pdf_name = f"{landing_run_id}_report.pdf"
    pdf_path = os.path.join(OUTPUT_DIR, pdf_name)
    report.generate_mission_report(
        pdf_path,
        state=state,
        landing=l_data,
        tex_path=os.path.join(OUTPUT_DIR, files["texture"]),
        hillshade_path=os.path.join(OUTPUT_DIR, files["hillshade"]),
        hazard_report_path=os.path.join(OUTPUT_DIR, f"{landing_run_id}_hazard_report.png"),
        process_info=process_info,
    )

    inst = re.sub(r"[^A-Za-z0-9_-]+", "", str(state["stats"].get("instrument", "Lunar")))
    mode = str(state["stats"].get("mode", "sfs")).upper()
    dl_name = f"Chandrayaan2_{inst}_{mode}_{landing_run_id}.pdf"
    return send_file(pdf_path, mimetype="application/pdf", as_attachment=True, download_name=dl_name)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    debug = _parse_bool(os.environ.get("FLASK_DEBUG"), default=True)
    app.run(host="0.0.0.0", port=port, debug=debug)
