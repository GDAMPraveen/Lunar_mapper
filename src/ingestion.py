import os
import zipfile
import xml.etree.ElementTree as ET
import numpy as np

PDS4_DTYPE_MAP = {
    "UnsignedByte": "u1",
    "SignedByte": "i1",
    "UnsignedLSB2": "<u2",
    "UnsignedMSB2": ">u2",
    "SignedLSB2": "<i2",
    "SignedMSB2": ">i2",
    "UnsignedLSB4": "<u4",
    "UnsignedMSB4": ">u4",
    "SignedLSB4": "<i4",
    "SignedMSB4": ">i4",
    "UnsignedLSB8": "<u8",
    "UnsignedMSB8": ">u8",
    "SignedLSB8": "<i8",
    "SignedMSB8": ">i8",
    "IEEE754LSBSingle": "<f4",
    "IEEE754MSBSingle": ">f4",
    "IEEE754LSBDouble": "<f8",
    "IEEE754MSBDouble": ">f8",
}

CORNER_TAGS = (
    "upper_left_latitude",
    "upper_left_longitude",
    "upper_right_latitude",
    "upper_right_longitude",
    "lower_left_latitude",
    "lower_left_longitude",
    "lower_right_latitude",
    "lower_right_longitude",
)

ARRAY_3D_TAGS = ("Array_3D_Image", "Array_3D_Spectrum")
ARRAY_2D_TAGS = ("Array_2D_Image", "Array_2D_Map")


def normalize_lon(lon):
    return float(((float(lon) + 180.0) % 360.0) - 180.0)


def _strip_ns(tag):
    return tag.split("}")[-1]


def _parse_dtype(data_type_str):
    dt = (data_type_str or "").strip()
    if dt in PDS4_DTYPE_MAP:
        return PDS4_DTYPE_MAP[dt]
    low = dt.lower()
    if "complex" in low:
        raise ValueError(f"Unsupported complex PDS4 data type: '{dt}'.")
    endian = ">" if "msb" in low else "<"
    if "real" in low or "float" in low or "ieee" in low:
        return f"{endian}f8" if ("64" in low or "double" in low) else f"{endian}f4"
    signed = "u" if "unsigned" in low else "i"
    if "64" in low or low.endswith("8"):
        return f"{endian}{signed}8"
    if "32" in low or low.endswith("4"):
        return f"{endian}{signed}4"
    if "16" in low or low.endswith("2"):
        return f"{endian}{signed}2"
    return "u1" if "unsigned" in low else "i1"


def _parse_corners(root):
    needed = set(CORNER_TAGS)
    blocks = []
    for parent in root.iter():
        found = {}
        for child in parent:
            tag = _strip_ns(child.tag).lower()
            if tag in needed and child.text and child.text.strip():
                try:
                    found[tag] = float(child.text.strip())
                except ValueError:
                    pass
        if len(found) == 8:
            blocks.append((_strip_ns(parent.tag), found))

    if blocks:
        chosen_name, chosen = blocks[0]
        for name, block in blocks:
            if "refined" in name.lower():
                chosen_name, chosen = name, block
                break
        normalized = {}
        for k, v in chosen.items():
            normalized[k] = normalize_lon(v) if k.endswith("longitude") else float(v)
        return normalized, chosen_name

    # Fallback: standard PDS4 cart:Bounding_Coordinates
    bound_keys = {
        "westernmost_longitude": None,
        "easternmost_longitude": None,
        "northernmost_latitude": None,
        "southernmost_latitude": None,
    }
    for elem in root.iter():
        tag = _strip_ns(elem.tag).lower()
        if tag in bound_keys and bound_keys[tag] is None and elem.text and elem.text.strip():
            try:
                bound_keys[tag] = float(elem.text.strip())
            except ValueError:
                pass
    if all(v is not None for v in bound_keys.values()):
        n = bound_keys["northernmost_latitude"]
        s = bound_keys["southernmost_latitude"]
        w = normalize_lon(bound_keys["westernmost_longitude"])
        e = normalize_lon(bound_keys["easternmost_longitude"])
        return {
            "upper_left_latitude": n, "upper_left_longitude": w,
            "upper_right_latitude": n, "upper_right_longitude": e,
            "lower_left_latitude": s, "lower_left_longitude": w,
            "lower_right_latitude": s, "lower_right_longitude": e,
        }, "Bounding_Coordinates"

    return None, None


def _infer_instrument(xml_text, explicit_name, is_3d, resolution):
    if explicit_name:
        return explicit_name
    upper = xml_text.upper()
    if is_3d or "IIRS" in upper:
        return "IIRS"
    if "OHRC" in upper:
        return "OHRC"
    if "TMC" in upper:
        return "TMC-2"
    if resolution is not None:
        if resolution <= 1.0:
            return "OHRC"
        if resolution >= 40.0:
            return "IIRS"
        return "TMC-2"
    return "Unknown"


def parse_pds4_metadata(xml_filepath):
    """Parse ISRO PRADAN PDS4 XML metadata for 2D (TMC-2/OHRC/DTM) and 3D (IIRS) products."""
    try:
        with open(xml_filepath, "r", encoding="utf-8", errors="replace") as f:
            xml_text = f.read()
        root = ET.fromstring(xml_text)
    except Exception as exc:
        print(f"[ingestion] XML parse error: {exc}")
        return None

    array_node = None
    is_3d = False
    for elem in root.iter():
        t = _strip_ns(elem.tag)
        if t in ARRAY_3D_TAGS:
            array_node = elem
            is_3d = True
            break
        if t in ARRAY_2D_TAGS and array_node is None:
            array_node = elem

    if array_node is None:
        return None

    axes = []
    dtype_str = "UnsignedByte"
    offset = 0
    for child in array_node:
        t = _strip_ns(child.tag)
        if t == "offset" and child.text and child.text.strip():
            try:
                offset = int(child.text.strip())
            except ValueError:
                offset = 0
        elif t == "Element_Array":
            for sub in child:
                if _strip_ns(sub.tag) == "data_type" and sub.text:
                    dtype_str = sub.text.strip()
        elif t == "Axis_Array":
            name, count, seq = "", 0, len(axes) + 1
            for sub in child:
                st = _strip_ns(sub.tag)
                txt = (sub.text or "").strip()
                if st == "axis_name":
                    name = txt.lower()
                elif st == "elements" and txt:
                    count = int(txt)
                elif st == "sequence_number" and txt:
                    seq = int(txt)
            if "band" in name or "spectral" in name:
                norm_name = "band"
            elif "line" in name or name in ("axis_1", "row"):
                norm_name = "line"
            elif "sample" in name or name in ("axis_2", "column"):
                norm_name = "sample"
            else:
                norm_name = name
            axes.append((seq, norm_name, count))

    axes.sort(key=lambda x: x[0])
    axis_order = [a[1] for a in axes]
    raw_shape = tuple(a[2] for a in axes)
    dim_map = {a[1]: a[2] for a in axes}

    bands = dim_map.get("band", 1) if is_3d else 1
    lines = dim_map.get("line", 0)
    samples = dim_map.get("sample", 0)
    if lines <= 0 or samples <= 0 or (is_3d and bands <= 0):
        return None

    try:
        dtype = _parse_dtype(dtype_str)
    except ValueError as exc:
        print(f"[ingestion] {exc}")
        return None

    referenced_file = None
    for elem in root.iter():
        if _strip_ns(elem.tag) == "File_Area_Observational":
            for sub in elem.iter():
                if _strip_ns(sub.tag) == "file_name" and sub.text and sub.text.strip():
                    referenced_file = sub.text.strip()
                    break
            break

    incidence = None
    emission = None
    solar_azimuth = None
    center_lat = None
    center_lon = None
    pixel_resolution = None
    explicit_instrument = None
    source_bands = None

    for elem in root.iter():
        tag = _strip_ns(elem.tag).lower()
        txt = (elem.text or "").strip()
        if not txt:
            continue
        if tag in ("instrument_name", "instrument") and explicit_instrument is None:
            explicit_instrument = txt
        elif tag == "source_band_indices" and source_bands is None:
            try:
                source_bands = [int(x) for x in txt.split(",") if x.strip()]
            except ValueError:
                pass
        elif tag in ("pixel_resolution", "spatial_resolution", "pixel_scale_x") and pixel_resolution is None:
            try:
                val = float(txt)
                if val > 0:
                    pixel_resolution = val
            except ValueError:
                pass
        elif tag in ("solar_incidence", "incidence_angle") and incidence is None:
            try:
                val = float(txt)
                if 0.0 <= val <= 90.0:
                    incidence = val
            except ValueError:
                pass
        elif tag in ("solar_azimuth", "sun_azimuth", "azimuth_angle") and solar_azimuth is None:
            try:
                solar_azimuth = float(txt) % 360.0
            except ValueError:
                pass
        elif tag in ("emission_angle", "emission", "viewing_angle") and emission is None:
            try:
                val = float(txt)
                if 0.0 <= val <= 90.0:
                    emission = val
            except ValueError:
                pass
        elif tag in ("center_latitude", "plat_center") and center_lat is None:
            try:
                val = float(txt)
                if -90.0 <= val <= 90.0:
                    center_lat = val
            except ValueError:
                pass
        elif tag in ("center_longitude", "plong_center") and center_lon is None:
            try:
                center_lon = normalize_lon(float(txt))
            except ValueError:
                pass

    corners, corner_source = _parse_corners(root)
    georef_source = "default_origin"
    if corners is not None:
        lats = [corners[k] for k in CORNER_TAGS if k.endswith("latitude")]
        lons = [corners[k] for k in CORNER_TAGS if k.endswith("longitude")]
        if max(lons) - min(lons) > 180.0:
            lons_u = [x + 360.0 if x < 0 else x for x in lons]
            center_lon = normalize_lon(sum(lons_u) / 4.0)
        else:
            center_lon = float(sum(lons) / 4.0)
        center_lat = float(sum(lats) / 4.0)
        georef_source = corner_source
    elif center_lat is not None and center_lon is not None:
        georef_source = "center_point"
    else:
        center_lat = 0.0 if center_lat is None else center_lat
        center_lon = 0.0 if center_lon is None else center_lon

    instrument = _infer_instrument(xml_text, explicit_instrument, is_3d, pixel_resolution)
    resolution_source = "pds4_xml" if pixel_resolution is not None else "default"
    if pixel_resolution is None:
        pixel_resolution = {"OHRC": 0.26, "TMC-2": 5.0, "IIRS": 80.0}.get(instrument, 5.0)

    incidence_source = "pds4_xml" if incidence is not None else "default"
    if incidence is None:
        incidence = 45.0

    emission_source = "pds4_xml" if emission is not None else "default"
    if emission is None:
        emission = 0.0

    return {
        "instrument": instrument,
        "is_3d": is_3d,
        "bands": int(bands),
        "lines": int(lines),
        "samples": int(samples),
        "axis_order": axis_order,
        "raw_shape": raw_shape,
        "dtype": dtype,
        "pds_data_type": dtype_str,
        "offset": int(max(offset, 0)),
        "pixel_resolution": float(pixel_resolution),
        "resolution_source": resolution_source,
        "incidence": float(incidence),
        "incidence_source": incidence_source,
        "emission": float(emission),
        "emission_source": emission_source,
        "solar_azimuth": float(solar_azimuth) if solar_azimuth is not None else None,
        "center_latitude": float(center_lat),
        "center_longitude": float(center_lon),
        "corners": corners,
        "corner_source": corner_source,
        "georef_source": georef_source,
        "source_bands": source_bands,
        "referenced_file": referenced_file,
    }


def safe_extract_pradan_zip(zip_path, dest_dir, max_uncompressed_bytes=300 * 1024 * 1024, max_files=250):
    """
    Safely extract a PRADAN-style .zip archive (zip-slip & streaming zip-bomb protected)
    and auto-pair an optical PDS4 (.xml + .img/.qub) product plus any optional DTM file.
    """
    if not zipfile.is_zipfile(zip_path):
        raise ValueError("Uploaded archive is not a valid ZIP file.")

    os.makedirs(dest_dir, exist_ok=True)
    dest_real = os.path.realpath(dest_dir)
    extracted = []
    total_bytes = 0

    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
        if len(infos) > max_files:
            raise ValueError(f"ZIP archive contains too many files ({len(infos)} > {max_files}).")

        for info in infos:
            norm_name = info.filename.replace("\\", "/")
            if norm_name.startswith("__MACOSX/") or "/__MACOSX/" in norm_name:
                continue
            if norm_name.startswith("/") or ".." in norm_name.split("/"):
                raise ValueError(f"Unsafe file path detected in ZIP archive: '{info.filename}'.")

            target_path = os.path.realpath(os.path.join(dest_real, *norm_name.split("/")))
            if os.path.commonpath([dest_real, target_path]) != dest_real:
                raise ValueError(f"ZIP entry escapes extraction directory: '{info.filename}'.")

            os.makedirs(os.path.dirname(target_path), exist_ok=True)
            with zf.open(info, "r") as src, open(target_path, "wb") as dst:
                while True:
                    chunk = src.read(1024 * 1024)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > max_uncompressed_bytes:
                        limit_mb = int(max_uncompressed_bytes / (1024 * 1024))
                        raise ValueError(
                            f"Uncompressed ZIP contents exceed the {limit_mb} MB server limit."
                        )
                    dst.write(chunk)
            extracted.append(target_path)

    xml_files = [p for p in extracted if p.lower().endswith(".xml")]
    bin_files = [p for p in extracted if p.lower().endswith((".img", ".qub", ".bin"))]
    tif_files = [p for p in extracted if p.lower().endswith((".tif", ".tiff"))]

    bin_by_base = {os.path.basename(p).lower(): p for p in bin_files}
    bin_by_stem = {os.path.splitext(os.path.basename(p))[0].lower(): p for p in bin_files}

    optical_pairs = []
    dtm_pairs = []

    for xp in xml_files:
        meta = parse_pds4_metadata(xp)
        if not meta:
            continue
        xbase = os.path.basename(xp).lower()
        xstem = os.path.splitext(xbase)[0]
        matched_bin = None
        if meta.get("referenced_file"):
            matched_bin = bin_by_base.get(os.path.basename(meta["referenced_file"]).lower())
        if matched_bin is None:
            matched_bin = bin_by_stem.get(xstem)
        if matched_bin is None and len(bin_files) == 1:
            matched_bin = bin_files[0]
        if matched_bin is None:
            continue

        is_dtm_name = ("dtm" in xbase or "dem" in xbase) and "oth" not in xbase
        if is_dtm_name and not meta["is_3d"]:
            dtm_pairs.append((xp, matched_bin))
        else:
            optical_pairs.append((xp, matched_bin))

    # Prefer non-orthorectified / calibrated optical files when multiple exist
    if not optical_pairs:
        raise ValueError(
            "No valid PDS4 optical product (.xml paired with .img/.qub) found inside the ZIP archive."
        )
    xml_path, img_path = optical_pairs[0]
    warnings = []
    if len(optical_pairs) > 1:
        warnings.append(
            f"ZIP contained {len(optical_pairs)} PDS4 products; loaded '{os.path.basename(xml_path)}'."
        )

    dtm_path = None
    dtm_xml_path = None
    dtm_tifs = [p for p in tif_files if "dtm" in os.path.basename(p).lower() or "dem" in os.path.basename(p).lower()]
    if dtm_tifs:
        dtm_path = dtm_tifs[0]
    elif dtm_pairs:
        dtm_xml_path, dtm_path = dtm_pairs[0]

    return {
        "xml_path": xml_path,
        "img_path": img_path,
        "dtm_path": dtm_path,
        "dtm_xml_path": dtm_xml_path,
        "warnings": warnings,
    }


def open_isro_memmap(data_filepath, metadata):
    """Open raw binary (.img/.qub) as a read-only NumPy memmap without loading into RAM."""
    raw_shape = tuple(metadata["raw_shape"])
    dtype = np.dtype(metadata["dtype"])
    offset = int(metadata["offset"])
    expected_bytes = offset + int(np.prod(raw_shape, dtype=np.int64)) * dtype.itemsize
    actual_bytes = os.path.getsize(data_filepath)
    if actual_bytes < expected_bytes:
        raise ValueError(
            f"Binary file is smaller than XML header expects "
            f"({actual_bytes} bytes < {expected_bytes} bytes for shape {raw_shape} {dtype})."
        )
    return np.memmap(data_filepath, dtype=dtype, mode="r", offset=offset, shape=raw_shape)


def close_memmap(mm):
    """Explicitly close a NumPy memmap so Windows releases the file lock."""
    if mm is None:
        return
    base = mm
    while getattr(base, "base", None) is not None and not isinstance(base, np.memmap):
        base = base.base
    mmap_obj = getattr(base, "_mmap", None)
    if mmap_obj is not None:
        try:
            mmap_obj.close()
        except Exception:
            pass


def extract_2d_view(mm, metadata, band_idx=None):
    """Return a zero-copy (lines, samples) view and the resolved band index."""
    axis_order = metadata["axis_order"]
    if metadata["is_3d"]:
        bands = metadata["bands"]
        if band_idx is None:
            band_idx = bands // 2
        band_idx = int(max(0, min(bands - 1, int(band_idx))))
        b_ax = axis_order.index("band")
        slices = [slice(None)] * 3
        slices[b_ax] = band_idx
        view = mm[tuple(slices)]
        rem = [a for a in axis_order if a != "band"]
        if rem == ["sample", "line"]:
            view = view.T
        return view, band_idx

    view = mm.T if axis_order == ["sample", "line"] else mm
    return view, None


def sample_spectral_profile(mm, metadata, max_samples=2000):
    """Compute a fast, sparsely sampled mean DN spectrum across all bands of a 3D cube."""
    if not metadata.get("is_3d"):
        return None
    bands = metadata["bands"]
    lines = metadata["lines"]
    samples = metadata["samples"]
    axis_order = metadata["axis_order"]
    source_bands = metadata.get("source_bands")

    stride = max(1, int(np.sqrt((lines * samples) / max_samples)))
    b_ax = axis_order.index("band")
    profile = []
    for b in range(bands):
        slices = [slice(None, None, stride)] * 3
        slices[b_ax] = b
        patch = np.asarray(mm[tuple(slices)], dtype=np.float32)
        valid = patch[np.isfinite(patch) & (patch > 0)]
        mean_val = round(float(valid.mean()), 2) if valid.size > 0 else None
        profile.append({
            "band": b,
            "source_band": int(source_bands[b]) if source_bands and b < len(source_bands) else b,
            "mean_dn": mean_val,
        })
    return profile


def read_isro_data(data_filepath, metadata):
    """Backwards-compatible alias returning a memmap (call close_memmap when finished)."""
    return open_isro_memmap(data_filepath, metadata)
