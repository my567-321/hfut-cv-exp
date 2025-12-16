import argparse
from ultralytics import YOLO
import cv2
import numpy as np
import os

def get_dominant_color_category(img, box):
    """
    简单的颜色分析，尝试推断共享单车品牌。
    注意：这只是一个基于HSV的简单启发式规则，受光照影响较大。
    """
    x1, y1, x2, y2 = map(int, box)
    # 稍微缩小ROI，只取中间部分，避免背景干扰
    h, w = y2 - y1, x2 - x1
    crop_x1 = x1 + int(w * 0.2)
    crop_x2 = x2 - int(w * 0.2)
    crop_y1 = y1 + int(h * 0.2)
    crop_y2 = y2 - int(h * 0.2)
    
    roi = img[crop_y1:crop_y2, crop_x1:crop_x2]
    if roi.size == 0: return "Unknown"
    
    hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    
    # 定义颜色范围 (HSV)
    # 黄色 (美团)
    lower_yellow = np.array([20, 43, 46])
    upper_yellow = np.array([34, 255, 255])
    
    # 蓝色 (哈啰)
    lower_blue = np.array([100, 43, 46])
    upper_blue = np.array([124, 255, 255])
    
    # 青色/绿色 (青桔)
    lower_cyan = np.array([35, 43, 46])
    upper_cyan = np.array([99, 255, 255])

    mask_yellow = cv2.inRange(hsv_roi, lower_yellow, upper_yellow)
    mask_blue = cv2.inRange(hsv_roi, lower_blue, upper_blue)
    mask_cyan = cv2.inRange(hsv_roi, lower_cyan, upper_cyan)
    
    y_count = cv2.countNonZero(mask_yellow)
    b_count = cv2.countNonZero(mask_blue)
    c_count = cv2.countNonZero(mask_cyan)
    
    counts = {'Meituan(Yellow)': y_count, 'Hello(Blue)': b_count, 'Qingju(Cyan)': c_count}
    max_color = max(counts, key=counts.get)
    
    # 如果最大颜色像素占比太少，则认为是普通自行车
    total_pixels = roi.shape[0] * roi.shape[1]
    if counts[max_color] < total_pixels * 0.05:
        return "Bicycle"
        
    return max_color

def detect_bikes(image_path, model_path='yolov8n.pt', output_path='result.jpg'):
    if not os.path.exists(image_path):
        print(f"Error: Image {image_path} not found.")
        return

    print(f"Loading YOLOv8 model from {model_path}...")
    # 加载模型
    model = YOLO(model_path) 

    print(f"Processing {image_path}...")
    # 读取图片用于后续自定义绘制
    original_img = cv2.imread(image_path)
    
    # 进行推理
    # 如果是训练后的模型，通常不需要指定 classes=[1]，因为模型可能只训练了 bicycle 这一类
    # 但为了兼容通用模型，我们检查一下模型的类别名
    target_classes = None
    if 'bicycle' in model.names.values():
        # 找到 bicycle 对应的 id
        for k, v in model.names.items():
            if v == 'bicycle':
                target_classes = [k]
                break
    
    results = model.predict(image_path, classes=target_classes, conf=0.25)
    
    result = results[0]
    boxes = result.boxes
    
    print(f"\nFound {len(boxes)} bicycles.")
    
    # 绘制结果
    annotated_img = original_img.copy()
    
    for box in boxes:
        # 获取坐标
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        conf = box.conf[0].item()
        
        # 颜色分析
        brand = get_dominant_color_category(original_img, [x1, y1, x2, y2])
        
        print(f" - Bike at ({int(x1)}, {int(y1)}): {brand} (Conf: {conf:.2f})")
        
        # 画框
        cv2.rectangle(annotated_img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
        
        # 写标签
        label = f"{brand} {conf:.2f}"
        t_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
        cv2.rectangle(annotated_img, (int(x1), int(y1)-t_size[1]-5), (int(x1)+t_size[0], int(y1)), (0, 255, 0), -1)
        cv2.putText(annotated_img, label, (int(x1), int(y1)-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

    # 保存结果
    cv2.imwrite(output_path, annotated_img)
    print(f"\nResult saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Shared Bike Detection using YOLOv8")
    parser.add_argument("--image", type=str, required=True, help="Path to input image")
    parser.add_argument("--output", type=str, default="result.jpg", help="Path to output image")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="Path to model file")
    
    args = parser.parse_args()
    
    detect_bikes(args.image, args.model, args.output)
