import os
import requests
from tqdm import tqdm
from zipfile import ZipFile

def download_file_with_resume(url, save_path):
    """
    Download a file with resume capability and a progress bar.
    
    Args:
        url (str): URL of the file to download.
        save_path (str): Path to save the downloaded file.
    """
    # Get the file size from the server
    headers = {}
    if os.path.exists(save_path):
        headers['Range'] = f"bytes={os.path.getsize(save_path)}-"
    
    response = requests.get(url, stream=True, headers=headers)
    total_size = int(response.headers.get('content-length', 0)) + os.path.getsize(save_path) if 'Range' in headers else int(response.headers.get('content-length', 0))
    
    # Download with progress bar
    with open(save_path, "ab") as f, tqdm(
        desc=f"Downloading {os.path.basename(save_path)}",
        total=total_size,
        unit="B",
        unit_scale=True,
        unit_divisor=1024,
        initial=os.path.getsize(save_path),
        ascii=True,
    ) as bar:
        for chunk in response.iter_content(chunk_size=1024):
            if chunk:
                f.write(chunk)
                bar.update(len(chunk))

def download_coco_dataset(save_dir, dataset_type="train2017"):
    """
    Download COCO dataset (train2017, val2017, or annotations) and extract it.
    
    Args:
        save_dir (str): Directory to save the dataset.
        dataset_type (str): Type of dataset to download (train2017, val2017, annotations).
    """
    urls = {
        "train2017": "http://images.cocodataset.org/zips/train2017.zip",
        "val2017": "http://images.cocodataset.org/zips/val2017.zip",
        "test2017": "http://images.cocodataset.org/zips/test2017.zip",
        "annotations": "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
    }
    
    if dataset_type not in urls:
        print(f"Invalid dataset type: {dataset_type}. Choose from {list(urls.keys())}.")
        return
    
    url = urls[dataset_type]
    os.makedirs(save_dir, exist_ok=True)
    zip_path = os.path.join(save_dir, f"{dataset_type}.zip")
    
    # Download the dataset with resume support
    print(f"Downloading {dataset_type} from {url}...")
    download_file_with_resume(url, zip_path)
    print(f"Downloaded {dataset_type} to {zip_path}.")
    
    # Extract the dataset
    print(f"Extracting {dataset_type}...")
    with ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(save_dir)
    print(f"Extracted {dataset_type} to {save_dir}.")
    
    # Remove the zip file
    os.remove(zip_path)
    print(f"Removed zip file {zip_path}.")

if __name__ == "__main__":
    save_directory = "./coco_dataset"
    dataset_to_download = "train2017"  # Change to "val2017", "test2017", or "annotations" as needed
    download_coco_dataset(save_directory, dataset_to_download)