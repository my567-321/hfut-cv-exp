import torch
import torch.nn.functional as F
from train import Net
import cv2
import numpy as np
import argparse
import os

# Configuration
MODEL_PATH = "mnist_cnn.pt"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_model(model_path):
    if not os.path.exists(model_path):
        print(f"Error: Model file {model_path} not found. Run train.py first.")
        return None
    model = Net().to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()
    return model

def preprocess_digit(img_roi):
    # Resize to 28x28 while preserving aspect ratio
    h, w = img_roi.shape
    
    # Calculate padding to make it square
    if h > w:
        pad_w = (h - w) // 2
        img_roi = np.pad(img_roi, ((0, 0), (pad_w, pad_w)), 'constant', constant_values=0)
    else:
        pad_h = (w - h) // 2
        img_roi = np.pad(img_roi, ((pad_h, pad_h), (0, 0)), 'constant', constant_values=0)
    
    # Resize to 20x20 (leaving some margin like MNIST)
    img_roi = cv2.resize(img_roi, (20, 20), interpolation=cv2.INTER_AREA)
    
    # Pad to 28x28
    img_roi = np.pad(img_roi, ((4, 4), (4, 4)), 'constant', constant_values=0)
    
    # Normalize
    img_roi = img_roi.astype(np.float32) / 255.0
    
    # Add batch and channel dimensions: (1, 1, 28, 28)
    img_tensor = torch.tensor(img_roi).unsqueeze(0).unsqueeze(0).to(DEVICE)
    return img_tensor

def predict_contours(model, image_path):
    # Load image
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"Error: Could not read image {image_path}")
        return

    # Invert if background is white (common for photos)
    # Assuming white background with black digits
    # Check average intensity to decide
    if np.mean(img) > 127:
        img = 255 - img
    
    # Thresholding
    _, thresh = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Find contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Sort contours from left to right
    bounding_boxes = [cv2.boundingRect(c) for c in contours]
    if not bounding_boxes:
        print("No contours found.")
        return

    # Sort by x coordinate
    sorted_indices = sorted(range(len(bounding_boxes)), key=lambda k: bounding_boxes[k][0])
    
    predictions = []
    
    print(f"Found {len(contours)} contours.")
    
    # Create a copy for visualization
    vis_img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    for idx in sorted_indices:
        x, y, w, h = bounding_boxes[idx]
        
        # Filter small noise
        if w < 5 or h < 5:
            continue
            
        # Extract ROI
        roi = thresh[y:y+h, x:x+w]
        
        # Preprocess
        input_tensor = preprocess_digit(roi)
        
        # Predict
        with torch.no_grad():
            output = model(input_tensor)
            pred = output.argmax(dim=1).item()
            predictions.append(str(pred))
            
        print(f"Digit at x={x}: {pred}")
        
        # Draw rectangle and label on original image (for visualization)
        cv2.rectangle(vis_img, (x, y), (x+w, y+h), (0, 255, 0), 1)
        cv2.putText(vis_img, str(pred), (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    print(f"Predicted Sequence: {''.join(predictions)}")
    
    # Save result
    cv2.imwrite("inference_result.png", vis_img)
    print("Result saved to inference_result.png")

def predict_sliding_window(model, image_path, window_width=28, stride=14):
    # Load image
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"Error: Could not read image {image_path}")
        return

    # Invert if background is white
    if np.mean(img) > 127:
        img = 255 - img
        
    # Resize height to 28 to match MNIST roughly
    h, w = img.shape
    scale = 28 / h
    new_w = int(w * scale)
    img_resized = cv2.resize(img, (new_w, 28))
    
    # Threshold
    _, thresh = cv2.threshold(img_resized, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    predictions = []
    
    # Slide window
    for x in range(0, new_w - 28 + 1, stride):
        roi = thresh[:, x:x+28]
        
        # Preprocess (already 28x28, just normalize)
        roi_norm = roi.astype(np.float32) / 255.0
        input_tensor = torch.tensor(roi_norm).unsqueeze(0).unsqueeze(0).to(DEVICE)
        
        with torch.no_grad():
            output = model(input_tensor)
            pred = output.argmax(dim=1).item()
            prob = torch.exp(output).max().item()
            
        print(f"Window at x={x}: Pred={pred}, Prob={prob:.2f}")
        # Simple logic: if high confidence, add it. 
        # Real sliding window needs non-max suppression or similar.
        if prob > 0.9: 
            predictions.append(str(pred))
            
    print(f"Sliding Window Predictions (Raw): {' '.join(predictions)}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MNIST Inference")
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    parser.add_argument("--method", type=str, default="contours", choices=["contours", "sliding"], help="Method: contours or sliding")
    args = parser.parse_args()
    
    model = load_model(MODEL_PATH)
    if model:
        if args.method == "contours":
            predict_contours(model, args.image)
        else:
            predict_sliding_window(model, args.image)
