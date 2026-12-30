import numpy as np
import cv2
import matplotlib.pyplot as plt
import os

# Import our custom modular backend
import ingestion
import physics
import matcher
import manifold

def run_lunar_pipeline():
    print("==================================================")
    print("    ISRO CHANDRAYAAN TOPOLOGICAL MULTI-MODEL PIPELINE ")
    print("==================================================")
    
    # 1. Configuration: Easily toggle between TMC, OHRC, or IIRS datasets
    # (Update these variables or point them to your active data source path)
    sensor_mode = "tmc"  # Options: "tmc", "ohrc", "iirs"
    
    if sensor_mode in ["tmc", "ohrc"]:
        xml_file = r"C:\Users\PRAVEEN\Lunar_mapper\data\reference\tmc2_metadata.xml"
        data_file = r"C:\Users\PRAVEEN\Lunar_mapper\data\reference\tmc2_image.img"
        # Resolutions: OHRC is ~0.25m, TMC-2 is ~5m
        sensor_resolution_m = 0.25 if sensor_mode == "ohrc" else 5.0
    elif sensor_mode == "iirs":
        xml_file = r"C:\Users\PRAVEEN\Lunar_mapper\data\reference\iirs_metadata.xml"
        data_file = r"C:\Users\PRAVEEN\Lunar_mapper\data\reference\iirs_cube.qub"
        sensor_resolution_m = 20.0  # IIRS hyperspectral spatial resolution (~20m)
    else:
        raise ValueError(f"Unknown sensor mode: {sensor_mode}")

    if not os.path.exists(xml_file) or not os.path.exists(data_file):
        print(f"Error: Dataset files not found for {sensor_mode.upper()}. Please check paths.")
        return

    # --- PHASE 1: INGESTION ENGINE ---
    print(f"\n[Phase 1] Ingesting PDS4 metadata and raw binary for {sensor_mode.upper()}...")
    meta = ingestion.parse_pds4_metadata(xml_file)
    if not meta:
        print("Error: Failed to parse metadata.")
        return
        
    raw_data = ingestion.read_isro_data(data_file, meta)

    # Handle multi-band (IIRS 3D cube) vs single-band (TMC/OHRC 2D image)
    if meta['is_3d']:
        print("Extracting a robust spectral band slice from IIRS 3D Cube for feature matching...")
        # Select band index corresponding to ~1.5µm (typically robust to lunar regolith scattering)
        target_band_idx = min(100, meta['bands'] - 1)
        full_image = raw_data[target_band_idx, :, :]
    else:
        full_image = raw_data

    # Dynamically compute a safe tile region based on actual image dimensions
    total_lines, total_samples = meta['lines'], meta['samples']
    crop_h = min(2000, total_lines)
    crop_w = min(2000, total_samples)
    start_y = max(0, (total_lines // 2) - (crop_h // 2))
    start_x = max(0, (total_samples // 2) - (crop_w // 2))

    print(f"Extracting working tile from image center ({crop_h}x{crop_w})...")
    ref_tile_raw = full_image[start_y:start_y+crop_h, start_x:start_x+crop_w]

    # --- PHASE 2: PHYSICS-BASED PHOTOMETRIC CORRECTION ---
    print("\n[Phase 2] Applying photometric illumination normalization...")
    incidence = meta.get('incidence', 45.0) 
    emission = meta.get('emission', 0.0)
    
    ref_clean = physics.lunar_photometric_correction(
        ref_tile_raw, incidence, emission, method="lunar_lambert"
    )

    # Boost contrast for SIFT feature detection
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    ref_sift_ready = clahe.apply(ref_clean)

    # Simulate a Source image for pipeline validation
    print("Simulating a transformed Source image for correspondence testing...")
    rows, cols = ref_sift_ready.shape
    M = cv2.getRotationMatrix2D((cols/2, rows/2), angle=10, scale=1.2)
    src_sift_ready = cv2.warpAffine(ref_sift_ready, M, (cols, rows))

    # --- PHASE 3: GEOMETRIC FEATURE MATCHING & RANSAC ---
    print("\n[Phase 3] Running SIFT detection and RANSAC geometric verification...")
    kp_ref, kp_src, inliers, H = matcher.extract_and_match_features(ref_sift_ready, src_sift_ready)
    
    if H is None:
        print("Pipeline halted: Failed to find a valid Homography matrix.")
        return

    # --- PHASE 4: TOPOLOGICAL MANIFOLD MAPPING ---
    print("\n[Phase 4] Projecting matched pixels onto the 3D Lunar Manifold...")
    
    # Extract dynamic center coordinates parsed directly from PDS4 metadata (fallback to 0,0 if unlisted)
    center_lat = meta.get('center_latitude', 0.0) 
    center_lng = meta.get('center_longitude', 0.0)
    
    tile_h, tile_w = ref_sift_ready.shape
    
    if inliers:
        print(f"Topological Mapping Results (Top 3 Verified Craters):")
        for i in range(min(3, len(inliers))):
            match = inliers[i]
            ref_pt = kp_ref[match.queryIdx].pt
            
            lat, lon = manifold.pixel_to_latlon(
                ref_pt[0], ref_pt[1], 
                tile_w, tile_h, 
                center_lat, center_lng, 
                sensor_resolution_m
            )
            print(f"  -> Match {i+1}: Pixel ({ref_pt[0]:.1f}, {ref_pt[1]:.1f}) maps to {lat:.5f}° N, {lon:.5f}° E")

    print("\n[Pipeline Complete] Launching alignment visualization window...")
    matcher.visualize_registration(ref_sift_ready, src_sift_ready, kp_ref, kp_src, inliers, H)

if __name__ == "__main__":
    run_lunar_pipeline()