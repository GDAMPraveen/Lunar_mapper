import ingestion
import physics
import matplotlib.pyplot as plt
import cv2
import numpy as np
import os

def destripe_pushbroom_fallback(image_array):
    """
    A lightweight destriping algorithm for orbital pushbroom sensors.
    It removes vertical hardware stripes by normalizing the mean of each column.
    """
    # Calculate the mean of each column and the global mean
    col_means = np.mean(image_array, axis=0)
    global_mean = np.mean(image_array)
    
    # Create a correction factor for each column (avoid divide by zero)
    correction = global_mean / (col_means + 1e-6)
    
    # Apply correction, clip to valid 8-bit bounds, and convert back
    destriped = np.clip(image_array * correction, 0, 255)
    return destriped.astype(np.uint8)

def run_iirs_test():
    # --- THE PDS4 TRIFECTA ---
    xml_path = r"C:\Users\PRAVEEN\Lunar_mapper\data\source\iirs_metadata.xml"
    # We no longer need the .hdr file because our updated ingestion.py gets everything from the XML!
    qub_path = r"C:\Users\PRAVEEN\Lunar_mapper\data\source\iirs_cube.qub"  

    if not os.path.exists(xml_path) or not os.path.exists(qub_path):
        print(f"Error: Could not find files at {xml_path} or {qub_path}")
        return

    print("1. Parsing PDS4 XML for Physics Telemetry...")
    meta = ingestion.parse_pds4_metadata(xml_path)
    if not meta:
        return
        
    incidence = meta.get('incidence', 48.0) 
    emission = meta.get('emission', 0.0)
    print(f"   -> Sun Incidence: {incidence}°, Camera Emission: {emission}°")

    print("\n2. Parsing IIRS Hyperspectral Data Cube...")
    # Using our unified read_isro_data function
    cube = ingestion.read_isro_data(qub_path, meta)

    if cube is not None and meta.get('is_3d'):
        # 3. Extract a single Infrared layer (Band 80)
        # We ensure the band index doesn't exceed the actual number of bands
        target_band = min(80, meta['bands'] - 1)
        print(f"\n3. Extracting 2D Infrared Band {target_band}...")
        
        # In our ingestion module, the shape is (Bands, Lines, Samples)
        flat_image = cube[target_band, :, :]
        
        # 4. Dynamically Crop a working tile from the center
        print("\n4. Cropping working tile...")
        rows, cols = flat_image.shape
        center_y, center_x = rows // 2, cols // 2
        
        # Slice a 2000x2000 tile safely around the center
        start_y = max(0, center_y - 1000)
        end_y = min(rows, center_y + 1000)
        start_x = max(0, center_x - 1000)
        end_x = min(cols, center_x + 1000)
        ref_tile_raw = flat_image[start_y:end_y, start_x:end_x]

        # 5. Apply the Lunar Lambert Physics Correction!
        print("\n5. Applying Lunar Lambert Photometric Correction...")
        ref_clean = physics.lunar_photometric_correction(
            ref_tile_raw, incidence, emission, method="lunar_lambert"
        )
        
        # --- CLEAN UP THE HARDWARE STRIPES ---
        # Checks if you added 'destripe_pushbroom' to physics.py, otherwise uses the fallback
        if hasattr(physics, 'destripe_pushbroom'):
            ref_destriped = physics.destripe_pushbroom(ref_clean)
        else:
            print("   -> (Using local destripe fallback function)")
            ref_destriped = destripe_pushbroom_fallback(ref_clean)
        
        # Maximize contrast for viewing
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
        final_image = clahe.apply(ref_destriped)

        # Plot the final scientifically corrected image
        plt.figure(figsize=(10, 10))
        plt.title(f"IIRS Band {target_band} - Destriped & Corrected")
        plt.imshow(final_image, cmap='gray')
        plt.colorbar(label='Digital Number / Intensity')
        plt.axis('off')
        plt.show()
    else:
        print("Error: Data is not valid or is not a 3D Hyperspectral Cube.")

if __name__ == "__main__":
    run_iirs_test()