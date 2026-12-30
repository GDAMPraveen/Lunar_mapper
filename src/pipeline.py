import numpy as np
import cv2
import matplotlib.pyplot as plt

import ingestion
import physics
import matcher
import manifold  # Fixed: Added missing module import

def run_pipeline():
    # --- PHASE 1: INGESTION ---
    # (Ensure these paths still point to your files)
    xml_file = r"C:\Users\PRAVEEN\Lunar_mapper\data\reference\tmc2_metadata.xml"
    img_file = r"C:\Users\PRAVEEN\Lunar_mapper\data\reference\tmc2_image.img"
    
    meta = ingestion.parse_pds4_metadata(xml_file)
    if not meta: 
        print("Error: Failed to load metadata.")
        return
        
    # Fixed: Updated function name to match ingestion.py
    raw_image = ingestion.read_isro_data(img_file, meta)

    print("\nCropping a 2000x2000 tile...")
    # Fixed: Safe dynamic slicing so the pipeline doesn't crash on smaller test images
    img_h, img_w = raw_image.shape[:2]
    start_y = min(100000, max(0, img_h - 2000))
    start_x = min(1000, max(0, img_w - 2000))
    
    ref_tile_raw = raw_image[start_y:start_y+2000, start_x:start_x+2000] 

    # --- PHASE 2: PHYSICS ---
    # Fixed: Indentation corrected
    incidence = meta.get('incidence', 45.0) # Added safe fallback
    emission = meta.get('emission', 0.0)
    
    # 1. Apply the Mathematical Physics Correction
    ref_clean = physics.lunar_photometric_correction(
        ref_tile_raw, incidence, emission, method="lunar_lambert"
    )

    # 2. BOOST FOR SIFT: Maximize contrast so the algorithm can see the crater ridges
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
    ref_sift_ready = clahe.apply(ref_clean)

    # --- SIMULATE A SOURCE IMAGE ---
    print("\nSimulating a scaled/rotated Source image for testing...")
    rows, cols = ref_sift_ready.shape
    M = cv2.getRotationMatrix2D((cols/2, rows/2), angle=12, scale=1.4)
    src_sift_ready = cv2.warpAffine(ref_sift_ready, M, (cols, rows))

    # --- PHASE 3: MATCHING & REGISTRATION ---
    kp_ref, kp_src, inliers, H = matcher.extract_and_match_features(ref_sift_ready, src_sift_ready)
    
    # Visualize the final alignment!
    if H is not None:
        matcher.visualize_registration(ref_sift_ready, src_sift_ready, kp_ref, kp_src, inliers, H)
        
    # --- PHASE 4: TOPOLOGICAL PROJECTION ---
    # Fixed: Indentation corrected
    print("\n--- Phase 4: Manifold Mapping ---")
    
    # Chandrayaan-2 TMC typically has a resolution of 5 meters per pixel
    TMC_RESOLUTION = 5.0 
    
    # Fixed: Pulling actual coordinates from XML if available (fallback to 0.0)
    tile_center_lat = meta.get('center_latitude', 0.0)
    tile_center_lon = meta.get('center_longitude', 0.0)
    
    tile_h, tile_w = ref_sift_ready.shape
    
    if inliers:
        print("\nProjecting matched features onto 3D Lunar Manifold:")
        # Let's just look at the first 3 verified craters
        for i in range(min(3, len(inliers))):
            match = inliers[i]
            
            # Get the exact (x, y) pixel coordinates of the crater in the Reference image
            ref_pt = kp_ref[match.queryIdx].pt
            
            # Map it to Latitude and Longitude
            lat, lon = manifold.pixel_to_latlon(
                ref_pt[0], ref_pt[1], 
                tile_w, tile_h, 
                tile_center_lat, tile_center_lon, 
                TMC_RESOLUTION
            )
            
            print(f"Crater {i+1}: Image Pixel {ref_pt[0]:.1f}, {ref_pt[1]:.1f} -> Lunar Coords: {lat:.5f}° N, {lon:.5f}° E")

if __name__ == "__main__":
    run_pipeline()