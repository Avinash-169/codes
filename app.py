from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
import torch
import torch.nn as nn
from torchvision import transforms
import io
import json
import os
import models1
from contextlib import asynccontextmanager

# Load model and class mapping
MODEL_PATH = "resnet_model.pth"
CLASS_MAPPING_PATH = "class_mapping.json"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = None
class_mapping = None
num_classes = None
model_type = None

def load_model():
    """Load the trained ResNet model"""
    global model, class_mapping, num_classes, model_type
    
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}. Please train the model first.")
    
    if not os.path.exists(CLASS_MAPPING_PATH):
        raise FileNotFoundError(f"Class mapping file not found: {CLASS_MAPPING_PATH}")
    
    # Load class mapping
    with open(CLASS_MAPPING_PATH, 'r') as f:
        class_mapping = json.load(f)
    
    # Convert string keys to integers
    class_mapping = {int(k): v for k, v in class_mapping.items()}
    num_classes = len(class_mapping)
    
    # Load model checkpoint
    checkpoint = torch.load(MODEL_PATH, map_location=device)
    model_type = checkpoint.get('model_type', 'resnet50')
    num_classes = checkpoint.get('num_classes', num_classes)
    
    # Create model using the same architecture as training
    model = models1.ResNetImageClassifier(
        num_classes=num_classes,
        model_type=model_type,
        pretrained=False  # We're loading trained weights
    )
    
    # Load weights
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print(f"Model loaded successfully! Type: {model_type}, Classes: {num_classes}")

# Initialize model on startup
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    try:
        load_model()
        print("FastAPI server started successfully!")
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Please train the model first by running train_resnet.py")
    yield
    # Shutdown (if needed)

app = FastAPI(lifespan=lifespan)

# Image preprocessing
def preprocess_image(image_bytes):
    """Preprocess image for model input"""
    try:
        image = Image.open(io.BytesIO(image_bytes))
        
        # Convert to RGB if necessary
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Apply same transforms as training (matching Preprocess.py)
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        
        image_tensor = transform(image).unsqueeze(0)
        return image_tensor
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error processing image: {str(e)}")

@app.get("/", response_class=HTMLResponse)
async def read_root():
    """Serve the HTML interface"""
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """Predict the class of uploaded image"""
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded. Please train the model first.")
    
    # Check file type
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        # Read image
        image_bytes = await file.read()
        
        # Preprocess
        image_tensor = preprocess_image(image_bytes)
        image_tensor = image_tensor.to(device)
        
        # Predict
        with torch.no_grad():
            outputs = model(image_tensor)
            probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
            confidence, predicted = torch.max(probabilities, 0)
        
        # Get class name
        predicted_class_idx = predicted.item()
        predicted_class_name = class_mapping.get(predicted_class_idx, "Unknown")
        confidence_score = confidence.item() * 100
        
        # Get all class probabilities
        all_probs = {}
        for idx, prob in enumerate(probabilities):
            class_name = class_mapping.get(idx, f"Class {idx}")
            all_probs[class_name] = round(prob.item() * 100, 2)
        
        return JSONResponse({
            "predicted_class": predicted_class_name,
            "confidence": round(confidence_score, 2),
            "all_probabilities": all_probs
        })
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@app.get("/health")
async def health():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "device": str(device)
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

