import cv2
import numpy as np

def region_of_interest(img, vertices):
    """
    应用图像掩膜。
    只保留由 `vertices` 定义的多边形区域内的图像部分，其余部分设置为黑色。
    """
    # 定义一个与输入图像大小相同的空白掩膜
    mask = np.zeros_like(img)   
    
    # 根据输入图像的通道数定义填充颜色
    if len(img.shape) > 2:
        channel_count = img.shape[2]  # 例如 3 或 4
        ignore_mask_color = (255,) * channel_count
    else:
        ignore_mask_color = 255
        
    # 用填充颜色填充 "vertices" 定义的多边形内部    
    cv2.fillPoly(mask, vertices, ignore_mask_color)
    
    # 返回仅在掩膜像素非零的地方显示的图像
    masked_image = cv2.bitwise_and(img, mask)
    return masked_image

def draw_lines(img, lines, color=[0, 255, 0], thickness=5):
    """
    在图像上绘制线段。
    """
    if lines is None:
        return
    for line in lines:
        for x1, y1, x2, y2 in line:
            cv2.line(img, (x1, y1), (x2, y2), color, thickness)

def lane_detection_pipeline(image_path):
    # 1. 读取图像
    image = cv2.imread(image_path)
    if image is None:
        print(f"错误: 无法加载图像 {image_path}。请确保文件路径正确。")
        return

    # 创建副本用于绘制结果
    result_image = np.copy(image)
    
    # 2. 转换为灰度图
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # 3. 高斯模糊去噪
    kernel_size = 5
    blur_gray = cv2.GaussianBlur(gray, (kernel_size, kernel_size), 0)
    
    # 4. Canny 边缘检测
    low_threshold = 50
    high_threshold = 150
    edges = cv2.Canny(blur_gray, low_threshold, high_threshold)
    
    # 5. 感兴趣区域 (ROI) 选择
    # 假设相机安装在车前方，车道线通常位于图像的下半部分。
    imshape = image.shape
    height = imshape[0]
    width = imshape[1]
    
    # 定义梯形掩膜的顶点 (根据具体图像调整这些比例)
    # 这里定义了一个梯形，覆盖图像下方的车道区域
    vertices = np.array([[(0, height), 
                          (width * 0.45, height * 0.6), 
                          (width * 0.55, height * 0.6), 
                          (width, height)]], dtype=np.int32)
    
    masked_edges = region_of_interest(edges, vertices)
    
    # 6. 霍夫变换 (Hough Transform)
    rho = 1             # 距离分辨率 (像素)
    theta = np.pi/180   # 角度分辨率 (弧度)
    threshold = 15      # 最小投票数 (霍夫网格单元中的交点数)
    min_line_len = 40   # 组成一条线的最小像素数
    max_line_gap = 20   # 连接线段之间的最大像素间隙
    
    # 使用概率霍夫变换
    lines = cv2.HoughLinesP(masked_edges, rho, theta, threshold, np.array([]), 
                            minLineLength=min_line_len, maxLineGap=max_line_gap)
    
    # 7. 在原图上绘制检测到的线
    # 创建一个空白图像用于绘制线条
    line_image = np.zeros((height, width, 3), dtype=np.uint8)
    draw_lines(line_image, lines)
    
    # 将线条图像与原图叠加
    result = cv2.addWeighted(result_image, 0.8, line_image, 1, 0)

    # 显示结果
    cv2.imshow("Original", image)
    # cv2.imshow("Edges", edges) # 可选：查看边缘检测结果
    # cv2.imshow("ROI Masked Edges", masked_edges) # 可选：查看ROI结果
    cv2.imshow("Lane Detection Result", result)
    
    print("按任意键退出...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    # 请将此处替换为你拍摄的校园道路图像路径
    input_image_path = "campus_road.jpg" 
    lane_detection_pipeline(input_image_path)
