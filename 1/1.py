from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import os

# --- 1. 手动实现卷积函数 (核心算法) ---
def manual_convolve(image, kernel):
    """
    手动实现二维卷积，处理灰度图像
    image: 输入的灰度图 (H, W)
    kernel: 卷积核 (k_h, k_w)
    """
    h, w = image.shape
    k_h, k_w = kernel.shape
    
    # 计算padding大小 (保持输出尺寸不变)
    pad_h = k_h // 2
    pad_w = k_w // 2
    
    # 对图像进行边缘填充 (Zero padding)
    padded_image = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode='constant', constant_values=0)
    
    output = np.zeros_like(image, dtype=np.float32)
    
    # 滑动窗口操作
    for i in range(h):
        for j in range(w):
            # 提取感兴趣区域 (ROI)
            roi = padded_image[i:i+k_h, j:j+k_w]
            # 卷积运算：对应元素相乘并求和
            output[i, j] = np.sum(roi * kernel)
            
    return output

# --- 2. 辅助函数：归一化图像 ---
def normalize_image(img):
    """将卷积后的结果归一化到 0-255 并转为 uint8"""
    img = np.abs(img)
    img = (img / np.max(img)) * 255
    return img.astype(np.uint8)

# --- 3. 手动计算颜色直方图 ---
def manual_histogram(image_color):
    """
    手动计算RGB直方图
    返回: hist_r, hist_g, hist_b (每个都是长度256的数组)
    """
    hist_b = np.zeros(256)
    hist_g = np.zeros(256)
    hist_r = np.zeros(256)
    
    h, w, c = image_color.shape
    
    # 扁平化处理加速遍历
    b_flat = image_color[:, :, 0].flatten()
    g_flat = image_color[:, :, 1].flatten()
    r_flat = image_color[:, :, 2].flatten()
    
    # 统计频数
    for pix in b_flat: hist_b[pix] += 1
    for pix in g_flat: hist_g[pix] += 1
    for pix in r_flat: hist_r[pix] += 1
        
    return hist_b, hist_g, hist_r

# --- 4. 提取纹理特征 (基于一阶直方图统计量) ---
def extract_texture_features(image_gray):
    """
    提取一阶纹理特征：均值、标准差、熵
    """
    # 计算灰度直方图
    hist = np.zeros(256)
    flattened = image_gray.flatten()
    total_pixels = len(flattened)
    
    for pix in flattened:
        hist[pix] += 1
    
    # 计算概率分布 p(z)
    p = hist / total_pixels
    
    # 1. 均值 (Mean)
    levels = np.arange(256)
    mean = np.sum(levels * p)
    
    # 2. 标准差 (Standard Deviation)
    variance = np.sum(((levels - mean) ** 2) * p)
    std_dev = np.sqrt(variance)
    
    # 3. 熵 (Entropy) - 衡量纹理的不规则性
    mask = p > 0
    entropy = -np.sum(p[mask] * np.log2(p[mask]))
    
    features = np.array([mean, variance, std_dev, entropy])
    return features

# ================= 主程序 =================
if __name__ == "__main__":
    # 0. 读取图像 (使用Pillow)
    image_path = 'test_image.png' # 请确保目录下有这张图片
    try:
        img_color = Image.open(image_path).convert('RGB')
    except FileNotFoundError:
        print("错误：未找到图片，请将名为 test_image.jpg 的图片放入代码同级目录。")
        # 创建一个随机图片演示用，防止代码直接报错
        img_color = Image.fromarray(np.random.randint(0, 255, (300, 300, 3), dtype=np.uint8))

    # 转换为numpy数组
    img_color = np.array(img_color)
    img_gray = np.array(Image.fromarray(img_color).convert('L'))

    # --- 任务1 & 2: Sobel滤波 和 给定核滤波 ---

    # 题目给定的卷积核 (实际上是Sobel垂直边缘检测算子)
    kernel_given = np.array([
        [1, 0, -1],
        [2, 0, -2],
        [1, 0, -1]
    ])

    # Sobel 算子通常包含 X方向 和 Y方向
    kernel_x = kernel_given
    kernel_y = kernel_given.T

    print("正在进行卷积运算（可能需要几秒钟）...")

    # 计算给定核的滤波结果
    filtered_given = manual_convolve(img_gray, kernel_given)
    res_given = normalize_image(filtered_given)

    # 计算完整的 Sobel 滤波 (Gx 和 Gy 的结合)
    sobel_x = filtered_given # 已经算过了
    sobel_y = manual_convolve(img_gray, kernel_y)

    # Sobel 幅值计算: sqrt(Gx^2 + Gy^2)
    sobel_combined = np.sqrt(sobel_x**2 + sobel_y**2)
    res_sobel = normalize_image(sobel_combined)

    # --- 任务3: 颜色直方图可视化 ---
    print("正在计算颜色直方图...")
    hist_b, hist_g, hist_r = manual_histogram(img_color)

    # --- 任务4: 纹理特征提取并保存 ---
    print("正在提取纹理特征...")
    texture_features = extract_texture_features(img_gray)
    print(f"提取的纹理特征 (均值, 方差, 标准差, 熵): \n{texture_features}")

    # 保存纹理特征到 .npy 格式
    np.save('texture_features.npy', texture_features)
    print("纹理特征已保存至 texture_features.npy")

    # ================= 结果展示 =================

    plt.figure(figsize=(12, 10))

    # 1. 原图
    plt.subplot(2, 2, 1)
    plt.imshow(img_color)
    plt.title("Original Image")
    plt.axis('off')

    # 2. 给定卷积核滤波结果
    plt.subplot(2, 2, 2)
    plt.imshow(res_given, cmap='gray')
    plt.title("Filtered by Given Kernel (Vertical Edges)")
    plt.axis('off')

    # 3. Sobel 算子滤波结果 (全方位边缘)
    plt.subplot(2, 2, 3)
    plt.imshow(res_sobel, cmap='gray')
    plt.title("Sobel Operator Result (Magnitude)")
    plt.axis('off')

    # 4. 颜色直方图
    plt.subplot(2, 2, 4)
    plt.plot(hist_r, color='r', label='Red')
    plt.plot(hist_g, color='g', label='Green')
    plt.plot(hist_b, color='b', label='Blue')
    plt.title("Color Histogram (Manual Calculation)")
    plt.xlabel("Pixel Value")
    plt.ylabel("Count")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()
    # plt.show()

    # 保存结果图片
    plt.savefig("output_plot.jpg")
    Image.fromarray(res_sobel).save("output_sobel.jpg")
    Image.fromarray(res_given).save("output_given_kernel.jpg")
