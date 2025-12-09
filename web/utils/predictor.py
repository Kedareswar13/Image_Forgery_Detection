import os
import cv2
import numpy as np
import tensorflow as tf
from PIL import Image
import pandas as pd
from sklearn.preprocessing import StandardScaler
from config import IMG_SIZE, FEATURE_PATH
from utils.dip_utils import DIPFeatureExtractor

class ForgeryPredictor:
    def __init__(self):
        self.model = tf.keras.models.load_model(os.path.join('models', 'fusion_model.h5'))
        self.cnn_model = tf.keras.applications.VGG16(weights='imagenet', include_top=False, pooling='avg')
        # Enable visualization and set output directory to static folder
        self.dip_extractor = DIPFeatureExtractor(
            visualize=True,
            output_dir='web/static/dip_visualizations'
        )
        self.scaler = self.load_scaler()
        
        # Create visualization directories if they don't exist
        os.makedirs('web/static/dip_visualizations/Au', exist_ok=True)
        os.makedirs('web/static/dip_visualizations/Tp', exist_ok=True)

    def load_scaler(self):
        # Load the CSV containing DIP features and fit the scaler
        train_features = pd.read_csv(os.path.join(FEATURE_PATH, 'dip_features.csv'))
        # Record expected DIP feature column order used during training
        self.expected_dip_features = list(train_features.columns)
        scaler = StandardScaler()
        scaler.fit(train_features)
        return scaler

    def process_upload(self, file_path):
        # Process image: create a temporary processed version
        orig_path = file_path
        proc_path = os.path.join('web/static', 'temp.jpg')
        
        # Load and process original image
        img = Image.open(orig_path).convert('RGB')
        img.save(proc_path, 'JPEG', quality=75, optimize=True)
        
        # Extract DIP and CNN features
        dip_features = self.dip_extractor.extract_features(orig_path, proc_path, 'Tp')
        cnn_features = self.extract_cnn_features(proc_path)
        
        # Ensure prediction features match training columns
        dip_df = pd.DataFrame([dip_features])
        if hasattr(self, 'expected_dip_features'):
            missing = [c for c in self.expected_dip_features if c not in dip_df.columns]
            if missing:
                # Fill missing features with zeros (safe fallback); better: compute or impute
                for c in missing:
                    dip_df[c] = 0.0
            # Reorder columns to match training
            dip_df = dip_df.reindex(columns=self.expected_dip_features)

        # Scale DIP features before prediction
        dip_scaled = self.scaler.transform(dip_df)
        
        # Make prediction using fusion model
        prob = self.model.predict([cnn_features, dip_scaled])[0][0]
        
        # Clean up temporary file
        if os.path.exists(proc_path):
            os.remove(proc_path)
        
        return ('Tampered' if prob > 0.5 else 'Authentic'), round(max(prob, 1 - prob) * 100, 2)

    def extract_cnn_features(self, path):
        img = tf.keras.preprocessing.image.load_img(path, target_size=IMG_SIZE)
        x = tf.keras.preprocessing.image.img_to_array(img)
        x = tf.keras.applications.vgg16.preprocess_input(x)
        return self.cnn_model.predict(x[np.newaxis, ...], verbose=0)
