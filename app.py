import streamlit as st
import os
import shutil
import json
import requests
import zipfile
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from PIL import Image as PILImage
import pillow_heif
import subprocess

# Register HEIF opener for iPhone photos
pillow_heif.register_heif_opener()

# --- PAGE SETUP ---
st.set_page_config(page_title="Gas Pipe Inspector", page_icon="🛠️")
st.title("🛠️ Gas Pipe Inspector")
st.write("Upload a photo to detect defects.")

# --- MODEL LOADING LOGIC ---
# --- MODEL LOADING LOGIC ---
@st.cache_resource
def load_model():
    # Since we uploaded the files directly to GitHub, 
    # the model is in the current directory (".")
    MODEL_DIR = "." 
    
    # 1. Load the model directly from local files
    try:
        model_layer = tf.keras.layers.TFSMLayer(MODEL_DIR, call_endpoint='serving_default')
    except OSError:
        st.error("❌ Model files not found! Did you upload 'saved_model.pb' and the 'variables' folder to GitHub?")
        st.stop()

    # 2. Load Labels
    labels = []
    try:
        with open("metadata.json", "r") as f:
            labels = json.load(f)['labels']
    except:
        labels = None
        
    return model_layer, labels

# --- LOAD THE MODEL ---
try:
    prediction_layer, labels = load_model()
    st.success("✅ System Ready")
except Exception as e:
    st.error(f"Failed to load model: {e}")
    st.stop()

# --- PREDICTION HELPER ---
def predict_image(image_file):
    try:
        # Open image
        img = PILImage.open(image_file)
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        # Resize for AI Model (224x224)
        img_ai = img.resize((224, 224))
        img_arr = image.img_to_array(img_ai)
        norm_img = (img_arr / 127.5) - 1
        batch_stack = np.array([norm_img])
        
        # Predict
        outputs = prediction_layer(batch_stack)
        predictions = list(outputs.values())[0].numpy()[0]
        
        top_idx = np.argmax(predictions)
        conf = predictions[top_idx] * 100
        label = labels[top_idx] if labels else str(top_idx)
        
        return label, conf, img
    except Exception as e:
        return "Error", 0, None

# --- UI: TABS FOR MODES ---
tab1, tab2 = st.tabs(["📸 Single Photo", "📦 Batch (ZIP)"])

# TAB 1: SINGLE IMAGE
with tab1:
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg", "heic"])
    
    if uploaded_file is not None:
        label, conf, display_img = predict_image(uploaded_file)
        
        col1, col2 = st.columns(2)
        with col1:
            st.image(display_img, caption="Uploaded Image", use_column_width=True)
        with col2:
            st.subheader("Result")
            # Color code the result
            if conf > 80:
                st.success(f"**{label.upper()}**")
            else:
                st.warning(f"**{label.upper()}**")
            st.metric("Confidence", f"{conf:.1f}%")

# TAB 2: BATCH ZIP
with tab2:
    uploaded_zip = st.file_uploader("Upload a ZIP file", type="zip")
    
    if uploaded_zip is not None:
        if st.button("Process Batch"):
            results = []
            with zipfile.ZipFile(uploaded_zip, 'r') as z:
                # Iterate through files in zip
                for filename in z.namelist():
                    if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.heic')) and not filename.startswith('__MACOSX'):
                        with z.open(filename) as f:
                            label, conf, _ = predict_image(f)
                            results.append({"Filename": filename, "Prediction": label, "Confidence": f"{conf:.1f}%"})
            

            st.dataframe(results)
