import gradio as gr
import torch
from PIL import Image
import numpy as np
import cv2
import sys
from pathlib import Path

# Ensure src modules can be imported
sys.path.insert(0, ".")

from src.config import CLASS_NAMES, RESNET_NAME, CHECKPOINTS_DIR
from src.models import build_resnet34, get_last_conv_layer
from src.gradcam import GradCAM, overlay_heatmap
from src.dataset import get_val_transforms
from src.utils import denormalize

print("[INFO] Loading ResNet-34 model for inference...")
model = build_resnet34(pretrained=False)
model_path = CHECKPOINTS_DIR / f"best_{RESNET_NAME}.pt"
model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
model.eval()

target_layer = get_last_conv_layer(model, RESNET_NAME)
transform = get_val_transforms()

def predict(image):
    if image is None: return None, None
    
    # 1. Preprocess the image
    input_tensor = transform(image).unsqueeze(0)
    input_tensor.requires_grad_(True) # Required for Grad-CAM
    
    # 2. Make Prediction
    output = model(input_tensor)
    probabilities = torch.nn.functional.softmax(output[0], dim=0).detach()
    pred_class = torch.argmax(probabilities).item()
    
    # Format confidences for Gradio
    confidences = {CLASS_NAMES[i]: float(probabilities[i]) for i in range(5)}
    
    # 3. Generate Grad-CAM Heatmap
    gradcam = GradCAM(model, target_layer)
    heatmap = gradcam.generate(input_tensor, target_class=pred_class)
    gradcam.remove_hooks()
    
    # 4. Overlay heatmap on original image
    img_np = denormalize(input_tensor.squeeze(0).detach())
    overlay = overlay_heatmap(img_np, heatmap)
    
    return confidences, overlay

# Build the Web UI
app = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="Upload Retinal Fundus Image"),
    outputs=[
        gr.Label(num_top_classes=5, label="Prediction Confidence"),
        gr.Image(type="numpy", label="Grad-CAM Explainability Heatmap")
    ],
    title="👁️ Diabetic Retinopathy Detection AI",
    description="Upload a retinal fundus image to predict the severity of Diabetic Retinopathy (0 to 4). The AI will also generate a Grad-CAM heatmap showing the exact blood vessels and lesions it looked at to make its decision.",
    theme="default"
)

if __name__ == "__main__":
    print("[INFO] Starting Web Server... Open the local URL provided below in your browser!")
    app.launch(share=False)
