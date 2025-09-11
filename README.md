🧠 Garbage Classification with MobileNetV2

This project uses **TensorFlow** and **MobileNetV2** for image classification.  
The dataset is split into training and validation sets, with data augmentation and transfer learning applied to achieve **93–97% accuracy**.

---
🚀 Features
- Transfer Learning with **MobileNetV2 (ImageNet pretrained)**
- Two-phase training:
  1. **Feature Extraction** (freeze base model)
  2. **Fine-tuning** (unfreeze last 30 layers with low learning rate)
- **Data Augmentation** (flip, rotation, zoom, translation, etc.)
- **Callbacks**: EarlyStopping & ModelCheckpoint
- Visualization of **accuracy/loss curves** and **sample predictions**

---

## 📂 Project Structure
├── app_steamlit.py # Streamlit app for prediction
├── finalmodel.ipynb # Training script
├── best_model_finetuned.keras # model
├── README.md # Project documentation
└── requirements.txt # Python dependencies
