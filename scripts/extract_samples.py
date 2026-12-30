import json
import os
import xml.etree.ElementTree as ET
import numpy as np

# Overlap target shared by TMC-2, IIRS, and OHRC (degrees, 0-360 lon)
TARGET_LAT = 60.40
TARGET_LON = 355.45
OUT_DIR = "samples"
os.makedirs(OUT_DIR, exist_ok=True)


def inspect_corner_blocks(xml_path):
    """Find all parent elements containing all 4 corner lat/lon tags."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    needed = {
        "upper_left_latitude", "upper_left_longitude",
        "upper_right_latitude", "upper_right_longitude",
        "lower_left_latitude", "lower_left_longitude",
        "lower_right_latitude", "lower_right_longitude",
    }
    blocks = []
    for parent in root.iter():
        found = {}
        for child in parent:
            tag = child.tag.split("}")[-1].lower()
            if tag in needed and child.text and child.text.strip():
                found[tag] = float(child.text.strip())
        if len(found) == 8:
            blocks.append((parent.tag.split("}")[-1], found))

    # Prefer refined coordinates if present, otherwise first block
    chosen = blocks[0]
    for b in blocks:
        if "refined" in b[0].lower():
            chosen = b
            break
    return blocks, chosen


def inspect_extra_iirs_tags(xml_path):
    """Check if IIRS XML contains sun/phase angle or wavelength tags."""
    root = ET.parse(xml_path).getroot()
    hits = []
    for e in root.iter():
        tag = e.tag.split("}")[-1].lower()
        txt = (e.text or "").strip()
        if txt and any(k in tag for k in ["sun", "solar", "phase", "azimuth", "elevation", "angle", "emission"]):
            hits.append(f"{tag}={txt}")
    return hits[:15]


def bilinear(c, key, u, v):
    ul = c[f"upper_left_{key}"]
    ur = c[f"upper_right_{key}"]
    ll = c[f"lower_left_{key}"]
    lr = c[f"lower_right_{key}"]
    return (1 - v) * (1 - u) * ul + (1 - v) * u * ur + v * (1 - u) * ll + v * u * lr


def target_to_pixel(c, rows, cols, lat, lon):
    lat_top = 0.5 * (c["upper_left_latitude"] + c["upper_right_latitude"])
    lat_bot = 0.5 * (c["lower_left_latitude"] + c["lower_right_latitude"])
    v = np.clip((lat_top - lat) / (lat_top - lat_bot), 0.0, 1.0)
    lon_l = (1 - v) * c["upper_left_longitude"] + v * c["lower_left_longitude"]
    lon_r = (1 - v) * c["upper_right_longitude"] + v * c["lower_right_longitude"]
    u = np.clip((lon - lon_l) / (lon_r - lon_l), 0.0, 1.0)
    return int(round(v * rows)), int(round(u * cols))


def chip_corners(c, rows, cols, r0, r1, c0, c1):
    u0, u1 = c0 / cols, c1 / cols
    v0, v1 = r0 / rows, r1 / rows
    return {
        "upper_left_latitude": round(float(bilinear(c, "latitude", u0, v0)), 6),
        "upper_left_longitude": round(float(bilinear(c, "longitude", u0, v0)), 6),
        "upper_right_latitude": round(float(bilinear(c, "latitude", u1, v0)), 6),
        "upper_right_longitude": round(float(bilinear(c, "longitude", u1, v0)), 6),
        "lower_left_latitude": round(float(bilinear(c, "latitude", u0, v1)), 6),
        "lower_left_longitude": round(float(bilinear(c, "longitude", u0, v1)), 6),
        "lower_right_latitude": round(float(bilinear(c, "latitude", u1, v1)), 6),
        "lower_right_longitude": round(float(bilinear(c, "longitude", u1, v1)), 6),
    }


def write_pds4_xml(path, *, instrument, resolution, incidence, emission,
                   corners, data_type, is_3d=False, bands=1, lines=0, samples=0,
                   source_bands=None):
    if is_3d:
        axes_xml = f"""      <axes>3</axes>
      <Element_Array><data_type>{data_type}</data_type></Element_Array>
      <Axis_Array><axis_name>Band</axis_name><elements>{bands}</elements><sequence_number>1</sequence_number></Axis_Array>
      <Axis_Array><axis_name>Line</axis_name><elements>{lines}</elements><sequence_number>2</sequence_number></Axis_Array>
      <Axis_Array><axis_name>Sample</axis_name><elements>{samples}</elements><sequence_number>3</sequence_number></Axis_Array>"""
        arr_tag = "Array_3D_Image"
    else:
        axes_xml = f"""      <axes>2</axes>
      <Element_Array><data_type>{data_type}</data_type></Element_Array>
      <Axis_Array><axis_name>Line</axis_name><elements>{lines}</elements><sequence_number>1</sequence_number></Axis_Array>
      <Axis_Array><axis_name>Sample</axis_name><elements>{samples}</elements><sequence_number>2</sequence_number></Axis_Array>"""
        arr_tag = "Array_2D_Image"

    bands_tag = f"\n        <source_band_indices>{','.join(map(str, source_bands))}</source_band_indices>" if source_bands else ""

    xml_str = f"""<?xml version="1.0" encoding="UTF-8"?>
<Product_Observational>
  <Observation_Area>
    <Mission_Area>
      <Product_Parameters>
        <instrument_name>{instrument}</instrument_name>
        <pixel_resolution>{resolution}</pixel_resolution>
        <solar_incidence>{incidence}</solar_incidence>
        <emission_angle>{emission}</emission_angle>{bands_tag}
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
    <{arr_tag}>
      <offset>0</offset>
{axes_xml}
    </{arr_tag}>
  </File_Area_Observational>
</Product_Observational>
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(xml_str)


def norm_lon(lon):
    return round(((lon + 180.0) % 360.0) - 180.0, 6)


def main():
    manifest = []

    print("=== EXTRA IIRS ANGLE TAGS ===")
    print(inspect_extra_iirs_tags("data/source/iirs_metadata.xml"))

    configs = [
        {
            "id": "tmc2",
            "label": "TMC-2 Terrain Mapping (5.41 m/px)",
            "instrument": "TMC-2",
            "xml": "data/reference/tmc2_metadata.xml",
            "bin": "data/reference/tmc2_image.img",
            "out_bin": "tmc2_sample.img",
            "out_xml": "tmc2_sample.xml",
            "shape": (196547, 4000),
            "dtype": "<u2",
            "pds_dtype": "UnsignedLSB2",
            "resolution": 5.41,
            "incidence": 48.233106,
            "emission": 0.0,
            "chip_h": 1200,
            "chip_w": 1200,
            "is_3d": False,
        },
        {
            "id": "ohrc",
            "label": "OHRC High-Resolution (0.26 m/px)",
            "instrument": "OHRC",
            "xml": "data/source/ohrc_metadata.xml",
            "bin": "data/source/ohrc_image.img",
            "out_bin": "ohrc_sample.img",
            "out_xml": "ohrc_sample.xml",
            "shape": (90148, 12000),
            "dtype": "u1",
            "pds_dtype": "UnsignedByte",
            "resolution": 0.26,
            "incidence": 67.362052,
            "emission": 0.0,
            "chip_h": 1500,
            "chip_w": 1500,
            "is_3d": False,
        },
        {
            "id": "iirs",
            "label": "IIRS Hyperspectral Cube (86.5 m/px, 16 bands)",
            "instrument": "IIRS",
            "xml": "data/source/iirs_metadata.xml",
            "bin": "data/source/iirs_metadata.qub",
            "out_bin": "iirs_sample.qub",
            "out_xml": "iirs_sample.xml",
            "shape": (256, 11868, 250),
            "dtype": "<u2",
            "pds_dtype": "UnsignedLSB2",
            "resolution": 86.50,
            "incidence": 48.233106,  # Same orbital swath as TMC-2
            "emission": 0.0,
            "chip_h": 600,
            "chip_w": 250,
            "is_3d": True,
        },
    ]

    for cfg in configs:
        print(f"\n=== {cfg['instrument']} ===")
        blocks, (chosen_name, corners) = inspect_corner_blocks(cfg["xml"])
        print(f"Corner blocks found: {[b[0] for b in blocks]} -> using: {chosen_name}")

        mm = np.memmap(cfg["bin"], dtype=cfg["dtype"], mode="r", shape=cfg["shape"])
        rows, cols = (cfg["shape"][1], cfg["shape"][2]) if cfg["is_3d"] else cfg["shape"]
        rc, cc = target_to_pixel(corners, rows, cols, TARGET_LAT, TARGET_LON)

        r0 = max(0, min(rows - cfg["chip_h"], rc - cfg["chip_h"] // 2))
        c0 = max(0, min(cols - cfg["chip_w"], cc - cfg["chip_w"] // 2))
        r1, c1 = r0 + cfg["chip_h"], c0 + cfg["chip_w"]

        source_bands = None
        if cfg["is_3d"]:
            source_bands = [int(x) for x in np.linspace(0, cfg["shape"][0] - 1, 16)]
            chip = np.ascontiguousarray(mm[source_bands, r0:r1, c0:c1], dtype=cfg["dtype"])
        else:
            chip = np.ascontiguousarray(mm[r0:r1, c0:c1], dtype=cfg["dtype"])

        del mm

        # Save raw binary + XML
        out_bin_path = os.path.join(OUT_DIR, cfg["out_bin"])
        out_xml_path = os.path.join(OUT_DIR, cfg["out_xml"])
        chip.tofile(out_bin_path)

        sub_corners = chip_corners(corners, rows, cols, r0, r1, c0, c1)
        write_pds4_xml(
            out_xml_path,
            instrument=cfg["instrument"],
            resolution=cfg["resolution"],
            incidence=cfg["incidence"],
            emission=cfg["emission"],
            corners=sub_corners,
            data_type=cfg["pds_dtype"],
            is_3d=cfg["is_3d"],
            bands=chip.shape[0] if cfg["is_3d"] else 1,
            lines=cfg["chip_h"],
            samples=cfg["chip_w"],
            source_bands=source_bands,
        )

        # Stats sanity check
        nz_pct = 100.0 * np.count_nonzero(chip) / chip.size
        p1, p50, p99 = np.percentile(chip, [1, 50, 99])
        print(f"Slice rows[{r0}:{r1}] cols[{c0}:{c1}] -> shape {chip.shape}, size {os.path.getsize(out_bin_path)/1e6:.2f} MB")
        print(f"Values: min={chip.min()}, p1={p1:.1f}, median={p50:.1f}, p99={p99:.1f}, max={chip.max()}, non-zero={nz_pct:.2f}%")
        if cfg["dtype"] == "<u2":
            gt32k = 100.0 * np.sum(chip > 32767) / chip.size
            print(f"Values > 32767 (signed check): {gt32k:.3f}%")
        print(
            f"Bounds: lat [{sub_corners['lower_left_latitude']} .. {sub_corners['upper_left_latitude']}], "
            f"lon [{norm_lon(sub_corners['upper_left_longitude'])} .. {norm_lon(sub_corners['upper_right_longitude'])}]"
        )

        manifest.append({
            "id": cfg["id"],
            "label": cfg["label"],
            "instrument": cfg["instrument"],
            "xml_file": cfg["out_xml"],
            "img_file": cfg["out_bin"],
            "resolution_m": cfg["resolution"],
            "is_3d": cfg["is_3d"],
            "bands": chip.shape[0] if cfg["is_3d"] else 1,
            "source_bands": source_bands,
        })

    with open(os.path.join(OUT_DIR, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print("\nDone! Manifest saved to samples/manifest.json")


if __name__ == "__main__":
    main()
