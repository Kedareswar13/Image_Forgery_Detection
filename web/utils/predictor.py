import os
import cv2
import numpy as np
import tensorflow as tf
from PIL import Image
import pandas as pd
from sklearn.preprocessing import StandardScaler
from config import IMG_SIZE, FEATURE_PATH
from utils.dip_utils import DIPFeatureExtractor
import matplotlib.pyplot as plt
from tensorflow.keras.models import Model
import json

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
        
        # Generate CNN visualizations (Grad-CAM and activation chart)
        visuals = self.generate_cnn_visuals(proc_path, dip_df, os.path.splitext(os.path.basename(file_path))[0], 'Tp')

        # Clean up temporary file
        if os.path.exists(proc_path):
            os.remove(proc_path)
        # Return prediction, confidence, visuals, and DIP features for display
        return ('Tampered' if prob > 0.5 else 'Authentic'), round(max(prob, 1 - prob) * 100, 2), visuals, dip_features

    def extract_cnn_features(self, path):
        img = tf.keras.preprocessing.image.load_img(path, target_size=IMG_SIZE)
        x = tf.keras.preprocessing.image.img_to_array(img)
        x = tf.keras.applications.vgg16.preprocess_input(x)
        return self.cnn_model.predict(x[np.newaxis, ...], verbose=0)

    def _find_last_conv_layer(self):
        # Robustly find a last convolutional layer to use for Grad-CAM.
        # Prefer common VGG layer names, then search through nested models.
        candidates = ['block5_conv3', 'block4_conv3', 'conv5_block3_out', 'block5_conv2']
        for name in candidates:
            try:
                self.model.get_layer(name)
                return name
            except Exception:
                continue

        def scan(mod):
            for layer in reversed(getattr(mod, 'layers', [])):
                # If layer is a nested model, scan it recursively
                if isinstance(layer, tf.keras.Model):
                    found = scan(layer)
                    if found:
                        return found
                # Prefer conv layers by type or by naming convention
                if isinstance(layer, tf.keras.layers.Conv2D):
                    return layer.name
                if 'conv' in layer.name:
                    return layer.name
            return None

        return scan(self.model)

    def generate_cnn_visuals(self, img_path, dip_df, img_name, class_label):
        # Prepare output dir
        out_dir = os.path.join('web', 'static', 'cnn_visualizations', class_label)
        os.makedirs(out_dir, exist_ok=True)

        # Load and preprocess image
        img = tf.keras.preprocessing.image.load_img(img_path, target_size=IMG_SIZE)
        img_arr = tf.keras.preprocessing.image.img_to_array(img)
        x = tf.keras.applications.vgg16.preprocess_input(img_arr.copy())
        img_tensor = x[np.newaxis, ...]

        # Prepare DIP input
        dip_input = dip_df.values.astype('float32')

        # Find last conv layer name
        last_conv_name = self._find_last_conv_layer()
        if last_conv_name is None:
            return {'gradcam': None, 'activation_chart': None}

        # Build grad model
        last_conv_layer = self.model.get_layer(last_conv_name)
        grad_model = Model(inputs=self.model.inputs, outputs=[last_conv_layer.output, self.model.output])

        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model([img_tensor, dip_input])
            loss = predictions[:, 0]
        grads = tape.gradient(loss, conv_outputs)

        # Compute guided weights
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2)).numpy()
        conv_outputs = conv_outputs.numpy()[0]

        # Weighted sum of activations
        cam = np.zeros(conv_outputs.shape[0:2], dtype=np.float32)
        for i, w in enumerate(pooled_grads):
            cam += w * conv_outputs[:, :, i]

        # Process CAM
        cam = np.maximum(cam, 0)
        cam = cam / (cam.max() + 1e-8)
        cam_resized = cv2.resize(cam, (img_arr.shape[1], img_arr.shape[0]))
        heatmap = (cam_resized * 255).astype('uint8')
        heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(cv2.cvtColor(img_arr.astype('uint8'), cv2.COLOR_RGB2BGR), 0.6, heatmap_color, 0.4, 0)

        gradcam_path = os.path.join(out_dir, f"{img_name}_gradcam.png")
        cv2.imwrite(gradcam_path, overlay)

        # Activation chart: global average pooled activations per channel
        channel_avgs = conv_outputs.mean(axis=(0,1))
        top_k = min(20, len(channel_avgs))
        top_idx = np.argsort(channel_avgs)[-top_k:][::-1]

        plt.figure(figsize=(10,4))
        plt.bar(range(top_k), channel_avgs[top_idx])
        plt.xticks(range(top_k), [f'c{int(i)}' for i in top_idx], rotation=45)
        plt.title('Top CNN Channel Activations (last conv)')
        plt.tight_layout()
        act_path = os.path.join(out_dir, f"{img_name}_activations.png")
        plt.savefig(act_path)
        plt.close()

        # Return relative static paths for template use
        return {
            'gradcam': f'cnn_visualizations/{class_label}/{img_name}_gradcam.png',
            'activation_chart': f'cnn_visualizations/{class_label}/{img_name}_activations.png'
        }
