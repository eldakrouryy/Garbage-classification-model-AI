import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing import image
from PIL import Image
import os

# ---- Paths ----
MODEL_PATH = "best_model_finetuned.keras"       # غيّر لو الموديل في مكان تاني
DATA_PATH = r"L:\NTI summer training\project\garbage-dataset"   # المسار اللي فيه الفولدرات بتاعة الكلاسات

# ---- Load model ----
model = tf.keras.models.load_model(MODEL_PATH)

# ---- Get class names automatically from folders ----
class_names = sorted([d for d in os.listdir(DATA_PATH) if os.path.isdir(os.path.join(DATA_PATH, d))])

# ---- Streamlit UI ----
st.title("Image Classification App")
st.write("Upload an image and let the model predict its class.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="Uploaded Image", use_container_width=True)

    # ---- Preprocess ----
    img = img.resize((224, 224))  # غيّر الأبعاد حسب الموديل بتاعك
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0  # نفس normalization اللي دربت بيه

    # ---- Predict ----
    predictions = model.predict(img_array)
    predicted_index = np.argmax(predictions[0])
    predicted_class = class_names[predicted_index]
    confidence = float(np.max(predictions[0]) * 100)

    # ---- Show results ----
    st.subheader("Prediction Results")
    st.write(f"**Class:** {predicted_class}")
    st.write(f"**Confidence:** {confidence:.2f}%")
