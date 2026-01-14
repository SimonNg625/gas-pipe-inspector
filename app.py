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
# We use @st.cache_resource so this only runs once when the app starts
@st.cache_resource
def load_model():
    MODEL_ID = "A9tPZZssS"
    BASE_URL = f"https://teachablemachine.withgoogle.com/models/{MODEL_ID}/"
    DOWNLOAD_DIR = "raw_model_files"
    CONVERTED_DIR = "my_converted_model"

    # 1. Check if we need to download/convert
    if not os.path.exists(CONVERTED_DIR):
        with st.spinner(f"Downloading and Converting Model ({MODEL_ID})... This takes 30s the first time."):
            # Clean up old runs
            if os.path.exists(DOWNLOAD_DIR): shutil.rmtree(DOWNLOAD_DIR)
            os.makedirs(DOWNLOAD_DIR)

            # Download Files
            for jf in ["model.json", "metadata.json"]:
                r = requests.get(BASE_URL + jf)
                with open(os.path.join(DOWNLOAD_DIR, jf), "wb") as f:
                    f.write(r.content)

            # Download Weights
            with open(os.path.join(DOWNLOAD_DIR, "model.json"), "r") as f:
                model_json = json.load(f)
            
            for group in model_json.get("weightsManifest", []):
                for bin_path in group["paths"]:
                    r = requests.get(BASE_URL + bin_path)
                    with open(os.path.join(DOWNLOAD_DIR, bin_path), "wb") as f:
                        f.write(r.content)
            
            # Convert Model (Using System Command)
            # Note: We must ensure tensorflowjs is in the path
            command = [
                "tensorflowjs_converter", 
                "--input_format=tfjs_layers_model", 
                "--output_format=keras_saved_model", 
                f"{DOWNLOAD_DIR}/model.json", 
                CONVERTED_DIR
            ]
            subprocess.run(command, check=True)

    # 2. Load the converted model
    model_layer = tf.keras.layers.TFSMLayer(CONVERTED_DIR, call_endpoint='serving_default')

    # 3. Load Labels
    labels = []
    try:
        with open(os.path.join(DOWNLOAD_DIR, "metadata.json"), "r") as f:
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