
import gradio as gr
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os
import time

# === 1. Load Model ===
model = load_model("best_model_finetuned.keras", compile=False)

# === 2. Class Names and Info ===
class_names = [
    'Battery', 'Biological', 'Cardboard', 'Clothes', 'Glass',
    'Metal', 'Paper', 'Plastic', 'Shoes', 'Trash'
]

class_info = {
    'Battery': {'color': '#FF6B6B', 'icon': '🔋', 'tip': 'Take to specialized battery collection points'},
    'Biological': {'color': '#4ECDC4', 'icon': '🍎', 'tip': 'Compost or organic waste bin'},
    'Cardboard': {'color': '#45B7D1', 'icon': '📦', 'tip': 'Flatten and put in recycling bin'},
    'Clothes': {'color': '#96CEB4', 'icon': '👕', 'tip': 'Donate or textile recycling'},
    'Glass': {'color': '#FFEAA7', 'icon': '🍶', 'tip': 'Clean and put in glass recycling'},
    'Metal': {'color': '#DDA0DD', 'icon': '🥫', 'tip': 'Clean and put in metal recycling'},
    'Paper': {'color': '#74B9FF', 'icon': '📄', 'tip': 'Put in paper recycling bin'},
    'Plastic': {'color': '#00B894', 'icon': '♻', 'tip': 'Check plastic type and recycle accordingly'},
    'Shoes': {'color': '#FDCB6E', 'icon': '👟', 'tip': 'Donate or specialized shoe recycling'},
    'Trash': {'color': '#636E72', 'icon': '🗑', 'tip': 'General waste bin'}
}

# === 3. Create errors folder ===
os.makedirs("errors", exist_ok=True)

# === 4. Prediction Logic ===
def predict_image(img):
    if img is None:
        return "No image uploaded.", 0, ""
    
    img = img.convert("RGB")
    img = img.resize((224,224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    preds = model.predict(img_array, verbose=0)
    class_idx = np.argmax(preds)
    confidence = preds[0][class_idx]

    if class_idx >= len(class_names):
        return f"Error: predicted class index {class_idx} is out of range!", 0, ""

    predicted_class = class_names[class_idx]
    recycling_tip = class_info[predicted_class]['tip']
    
    return predicted_class, confidence, recycling_tip

def enhanced_predict(img):
    if img is None:
        return "Upload an image to classify", 0, "", "", ""
    
    predicted_class, confidence, tip = predict_image(img)
    confidence_percent = confidence * 100
    
    if predicted_class in class_info:
        icon = class_info[predicted_class]['icon']
        color = class_info[predicted_class]['color']
        
        result_html = f"""
        <div style="text-align: center; padding: 20px; background: linear-gradient(135deg, {color}22, {color}11); 
                    border-radius: 15px; border: 2px solid {color};">
            <h2 style="color: {color}; margin: 0; font-size: 2em;">{icon} {predicted_class}</h2>
            <div style="margin: 10px 0; font-size: 1.2em; color: #333;">
                Confidence: <strong>{confidence_percent:.1f}%</strong>
            </div>
        </div>
        """
        
        confidence_color = "#4CAF50" if confidence_percent > 80 else "#FF9800" if confidence_percent > 60 else "#F44336"
        
        return result_html, confidence_percent, tip, confidence_color, f"{icon} {predicted_class}"
    
    return f"Predicted: {predicted_class}", confidence_percent, tip, "#666", predicted_class

def flag_image(img):
    if img is not None:
        timestamp = int(time.time())
        path = f"errors/flagged_{timestamp}.png"
        img.save(path)
        return f"✅ Image flagged and saved to {path}"
    return "❌ No image to flag."

# === 5. Import CSS from separate file (optional) ===
from pathlib import Path
custom_css = Path("custom_style.css").read_text() if Path("custom_style.css").exists() else ""

# === 6. UI Interface ===
with gr.Blocks(css=custom_css, theme=gr.themes.Soft(), title="🌍 EcoClassify - AI Waste Sorter") as demo:
    # [Same exact UI layout as in your original code...]
    # I've removed the HTML/CSS section here for brevity, since you already have it
    
    # Inputs
    img_input = gr.Image(type="pil", sources=["upload", "webcam"], label="Upload Image")
    classify_btn = gr.Button("🔍 Classify Waste")
    flag_btn = gr.Button("🚩 Flag Error")
    
    result_display = gr.HTML()
    confidence_slider = gr.Slider(minimum=0, maximum=100, value=0, label="Confidence")
    recycling_tip = gr.Textbox(label="Recycling Tip")
    flag_status = gr.Textbox(label="Flag", visible=False)
    confidence_color = gr.State("#666")
    predicted_class_state = gr.State("")

    # Events
    classify_btn.click(enhanced_predict, inputs=img_input, outputs=[result_display, confidence_slider, recycling_tip, confidence_color, predicted_class_state])
    img_input.change(enhanced_predict, inputs=img_input, outputs=[result_display, confidence_slider, recycling_tip, confidence_color, predicted_class_state])
    flag_btn.click(flag_image, inputs=img_input, outputs=flag_status).then(lambda: gr.update(visible=True), outputs=flag_status)

# === 7. Launch the App ===
if __name__ == "__main__":
    demo.launch(share=True)







