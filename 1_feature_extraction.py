import os
import pandas as pd
from tqdm import tqdm
from PIL import Image
from config import DATA_PATH, PROCESSED_PATH, FEATURE_PATH, QUALITY, MASK_PATH
from utils.dip_utils import DIPFeatureExtractor

def process_images():
    """Resave images with compression and create metadata"""
    dip = DIPFeatureExtractor(visualize=True)
    metadata = []
    dip_features = []
    error_count = 0

    # Create required directories
    os.makedirs(MASK_PATH, exist_ok=True)

    for label in ['Au', 'Tp']:
        class_path = os.path.join(DATA_PATH, label)
        images = [img for img in os.listdir(class_path) 
                if img.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        for img_name in tqdm(images, desc=f"Processing {label}"):
            orig_path = os.path.join(class_path, img_name)
            base_name = os.path.splitext(img_name)[0]
            proc_path = os.path.join(PROCESSED_PATH, f"{label}_{base_name}.jpg")
            
            try:
                # Load and verify original image
                orig_img = Image.open(orig_path).convert('RGB')
                
                # Save with compression
                orig_img.save(proc_path, 'JPEG', quality=QUALITY, optimize=True)
                
                # Verify processed image exists
                if not os.path.exists(proc_path):
                    raise FileNotFoundError(f"Processed image not created: {proc_path}")
                
                # Extract features with additional validation
                features = dip.extract_features(orig_path, proc_path, label)
                if not features:
                    print(f"Skipping {orig_path} - feature extraction failed")
                    continue
                
                # Store results
                dip_features.append(features)
                metadata.append({
                    'original_path': orig_path,
                    'processed_path': proc_path,
                    'label': 0 if label == 'Au' else 1
                })

            except Exception as e:
                error_count += 1
                print(f"\nError processing {orig_path}: {str(e)}")
                # Clean up partial files
                if os.path.exists(proc_path):
                    os.remove(proc_path)

    # Save data with validation
    if metadata:
        df_meta = pd.DataFrame(metadata)
        df_meta.to_csv(os.path.join(DATA_PATH, 'metadata.csv'), index=False)
        
        df_dip = pd.DataFrame(dip_features)
        df_dip.to_csv(os.path.join(FEATURE_PATH, 'dip_features.csv'), index=False)
        
        print(f"\nSuccessfully processed {len(df_meta)} images")
        print(f"Tamper masks saved to: {os.path.abspath(MASK_PATH)}")
        if error_count > 0:
            print(f"Encountered {error_count} errors (check output for details)")
    else:
        print("No images processed successfully - check input data and error messages")

if __name__ == '__main__':
    # Clean previous runs
    for dir_path in [PROCESSED_PATH, FEATURE_PATH]:
        if os.path.exists(dir_path):
            for f in os.listdir(dir_path):
                os.remove(os.path.join(dir_path, f))
    
    os.makedirs(PROCESSED_PATH, exist_ok=True)
    os.makedirs(FEATURE_PATH, exist_ok=True)
    
    process_images()