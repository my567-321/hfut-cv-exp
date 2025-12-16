import requests
import zipfile
import json
import os
import shutil
from pathlib import Path
import random
from concurrent.futures import ThreadPoolExecutor
from ultralytics import YOLO
import yaml
import time
from tqdm import tqdm

# Configuration
NUM_IMAGES = 1000  # 想要下载的图片数量
DATASET_DIR = Path('./datasets/coco_bike_subset')
ANNOTATIONS_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
ANNOTATIONS_ZIP = DATASET_DIR / "annotations_trainval2017.zip"
ANNOTATIONS_FILE = DATASET_DIR / "annotations/instances_train2017.json"

def download_file(url, dest):
    if dest.exists():
        print(f"File {dest} already exists. Skipping download.")
        return
    
    print(f"Downloading {url}...")
    with requests.get(url, stream=True) as response:
        response.raise_for_status()
        total_size = int(response.headers.get('content-length', 0))
        chunk_size = 8192
        
        # Use tqdm for progress bar
        with tqdm(total=total_size, unit='B', unit_scale=True, desc=str(dest.name)) as pbar:
            with open(dest, 'wb') as f:
                for chunk in response.iter_content(chunk_size=chunk_size):
                    if chunk:  # Filter out keep-alive new chunks
                        f.write(chunk)
                        pbar.update(len(chunk))
    print("Download complete.")

def download_image(args):
    url, dest = args
    if dest.exists():
        return
    try:
        response = requests.get(url, timeout=10)
        if response.status_code == 200:
            with open(dest, 'wb') as f:
                f.write(response.content)
    except Exception as e:
        print(f"Failed to download {url}: {e}")

def convert_bbox_to_yolo(bbox, img_w, img_h):
    # COCO: [x_min, y_min, width, height]
    # YOLO: [x_center, y_center, width, height] normalized
    x, y, w, h = bbox
    
    x_center = (x + w / 2) / img_w
    y_center = (y + h / 2) / img_h
    w_norm = w / img_w
    h_norm = h / img_h
    
    return [x_center, y_center, w_norm, h_norm]

def prepare_dataset():
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    
    # 1. Download Annotations
    download_file(ANNOTATIONS_URL, ANNOTATIONS_ZIP)
    
    # 2. Extract Annotations
    if not ANNOTATIONS_FILE.exists():
        print("Extracting annotations...")
        with zipfile.ZipFile(ANNOTATIONS_ZIP, 'r') as zip_ref:
            zip_ref.extractall(DATASET_DIR)
            
    # 3. Parse JSON to find bicycles
    print("Parsing annotations (this may take a moment)...")
    with open(ANNOTATIONS_FILE, 'r') as f:
        coco = json.load(f)
        
    # Find category ID for 'bicycle'
    cat_id = None
    for cat in coco['categories']:
        if cat['name'] == 'bicycle':
            cat_id = cat['id']
            break
            
    if cat_id is None:
        raise ValueError("Category 'bicycle' not found in COCO annotations.")
    
    print(f"Found 'bicycle' category ID: {cat_id}")
    
    # Find images containing bicycles
    img_ids_with_bike = set()
    img_id_to_anns = {}
    
    for ann in coco['annotations']:
        if ann['category_id'] == cat_id:
            img_id = ann['image_id']
            img_ids_with_bike.add(img_id)
            if img_id not in img_id_to_anns:
                img_id_to_anns[img_id] = []
            img_id_to_anns[img_id].append(ann)
            
    print(f"Total images with bicycles in train2017: {len(img_ids_with_bike)}")
    
    # Sample images
    selected_img_ids = random.sample(list(img_ids_with_bike), min(NUM_IMAGES, len(img_ids_with_bike)))
    print(f"Selected {len(selected_img_ids)} images for dataset.")
    
    # Create directories
    (DATASET_DIR / 'images/train').mkdir(parents=True, exist_ok=True)
    (DATASET_DIR / 'labels/train').mkdir(parents=True, exist_ok=True)
    # We use the same for val for this simple experiment
    (DATASET_DIR / 'images/val').mkdir(parents=True, exist_ok=True)
    (DATASET_DIR / 'labels/val').mkdir(parents=True, exist_ok=True)
    
    # 4. Download Images and Create Labels
    print("Downloading images and generating labels...")
    
    download_tasks = []
    
    # Create a lookup for image info
    img_info = {img['id']: img for img in coco['images'] if img['id'] in selected_img_ids}
    
    for img_id in selected_img_ids:
        info = img_info[img_id]
        file_name = info['file_name']
        coco_url = info['coco_url']
        
        # Paths
        img_dest = DATASET_DIR / 'images/train' / file_name
        label_dest = DATASET_DIR / 'labels/train' / file_name.replace('.jpg', '.txt')
        
        # Add to download queue
        download_tasks.append((coco_url, img_dest))
        
        # Generate Label File
        anns = img_id_to_anns[img_id]
        with open(label_dest, 'w') as f:
            for ann in anns:
                bbox = ann['bbox']
                yolo_bbox = convert_bbox_to_yolo(bbox, info['width'], info['height'])
                # Class 0 for our single-class dataset
                line = f"0 {' '.join(map(str, yolo_bbox))}\n"
                f.write(line)
                
    # Parallel Download
    with ThreadPoolExecutor(max_workers=10) as executor:
        list(executor.map(download_image, download_tasks))
        
    # Copy a few to val set (just symlink or copy for simplicity)
    print("Creating validation set...")
    val_count = int(len(selected_img_ids) * 0.1)
    for i in range(val_count):
        file_name = img_info[selected_img_ids[i]]['file_name']
        src_img = DATASET_DIR / 'images/train' / file_name
        src_label = DATASET_DIR / 'labels/train' / file_name.replace('.jpg', '.txt')
        
        if src_img.exists():
            shutil.copy(src_img, DATASET_DIR / 'images/val' / file_name)
            shutil.copy(src_label, DATASET_DIR / 'labels/val' / file_name.replace('.jpg', '.txt'))

    # 5. Create YAML
    yaml_content = {
        'path': str(DATASET_DIR.absolute()),
        'train': 'images/train',
        'val': 'images/val',
        'names': {
            0: 'bicycle'
        }
    }
    
    yaml_path = DATASET_DIR / 'bicycle_subset.yaml'
    with open(yaml_path, 'w') as f:
        yaml.dump(yaml_content, f)
        
    print(f"Dataset prepared at {DATASET_DIR}")
    return str(yaml_path)

def train_model():
    # 1. Prepare Data
    try:
        yaml_path = prepare_dataset()
    except Exception as e:
        print(f"Error preparing dataset: {e}")
        return

    # 2. Load Model
    print("Loading YOLOv8n model...")
    model = YOLO('yolov8n.pt')
    
    # 3. Train
    print("Starting training...")
    results = model.train(
        data=yaml_path,
        epochs=10,
        imgsz=640,
        batch=16,
        project='runs/detect',
        name='train_bicycle_1k',
        exist_ok=True
    )
    
    print(f"Training completed. Best model saved at: {results.save_dir}/weights/best.pt")

if __name__ == "__main__":
    train_model()
