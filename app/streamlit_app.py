import streamlit as st
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np
import pandas as pd
import os
import json

IMG_SIZE = 224

# ---------------- PATH SETUP ----------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "model.h5")
CLASS_PATH = os.path.join(BASE_DIR, "models", "classes.json")

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_my_model():
    return load_model(MODEL_PATH)

model = load_my_model()

# ---------------- LOAD CLASSES ----------------
with open(CLASS_PATH, "r") as f:
    class_indices = json.load(f)

# Sort classes correctly (VERY IMPORTANT)
classes = sorted(class_indices, key=class_indices.get)

# ---------------- UI ----------------
st.title("🌱 Soil Type Classification App")

uploaded_file = st.file_uploader(
    "Upload Soil Image",
    type=["jpg", "jpeg", "png"]
)

# ---------------- PREDICTION ----------------
if uploaded_file is not None:
    # Read image
    img = Image.open(uploaded_file).convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE))

    st.image(img, caption="Uploaded Image", use_container_width=True)

    # Preprocess
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    prediction = model.predict(img_array)

    predicted_class = classes[np.argmax(prediction)]
    confidence = float(np.max(prediction)) * 100

    # Output
    st.success(f"🌾 Predicted Soil Type: {predicted_class}")
    st.info(f"📊 Confidence: {confidence:.2f}%")

    # Chart
    st.subheader("📊 Prediction Probabilities")

    prob_df = pd.DataFrame({
        "Soil Type": classes,
        "Probability": prediction[0]
    }).set_index("Soil Type")

    st.bar_chart(prob_df)