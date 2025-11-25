#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Popart风格照片生成器
将图片转换为Andy Warhol风格的波普艺术作品
"""

import cv2
import numpy as np
import os


def find_dominant_colors(image, k=6):
    """
    使用K-means聚类找到图像中最重要的k种颜色
    
    Args:
        image: 输入图像(BGR格式)
        k: 要提取的颜色数量
    
    Returns:
        centers: k个聚类中心(颜色值)
        labels: 每个像素所属的聚类标签
    """
    # 将图像重塑为二维数组(每行一个像素)
    pixels = image.reshape((-1, 3))
    pixels = np.float32(pixels)
    
    # K-means聚类参数
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
    _, labels, centers = cv2.kmeans(pixels, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
    
    # 将中心转换回uint8
    centers = np.uint8(centers)
    
    return centers, labels


def create_popart_variant(image, original_colors, variant_colors):
    """
    创建一个Popart风格变体，将原始颜色替换为新颜色
    
    Args:
        image: 原始图像
        original_colors: 原始主要颜色
        variant_colors: 替换后的颜色
    
    Returns:
        变换后的图像
    """
    pixels = image.reshape((-1, 3))
    pixels = np.float32(pixels)
    
    # 找到每个像素最接近的原始颜色
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
    _, labels, _ = cv2.kmeans(pixels, len(original_colors), None, criteria, 10, cv2.KMEANS_PP_CENTERS)
    
    # 用新颜色替换
    labels = labels.flatten()
    new_image = variant_colors[labels]
    new_image = new_image.reshape(image.shape)
    
    return new_image


def generate_popart_colors():
    """
    生成6组Popart风格的鲜艳配色方案
    每组包含6种颜色
    
    Returns:
        6组配色方案，每组6个BGR颜色
    """
    color_schemes = [
        # 方案1: 红色系
        np.array([
            [0, 0, 255],      # 鲜红
            [0, 255, 255],    # 黄色
            [255, 0, 255],    # 品红
            [0, 165, 255],    # 橙色
            [128, 0, 128],    # 紫色
            [0, 0, 128]       # 深红
        ], dtype=np.uint8),
        
        # 方案2: 蓝色系
        np.array([
            [255, 255, 0],    # 青色
            [255, 0, 0],      # 蓝色
            [255, 255, 255],  # 白色
            [128, 0, 0],      # 深蓝
            [255, 200, 0],    # 天蓝
            [200, 100, 0]     # 海蓝
        ], dtype=np.uint8),
        
        # 方案3: 绿色系
        np.array([
            [0, 255, 0],      # 绿色
            [0, 255, 255],    # 黄色
            [255, 255, 0],    # 青色
            [0, 128, 0],      # 深绿
            [0, 200, 100],    # 春绿
            [0, 128, 255]     # 橙色
        ], dtype=np.uint8),
        
        # 方案4: 黄色系
        np.array([
            [0, 255, 255],    # 黄色
            [0, 165, 255],    # 橙色
            [0, 0, 255],      # 红色
            [0, 128, 255],    # 深橙
            [128, 255, 255],  # 浅黄
            [0, 215, 255]     # 金色
        ], dtype=np.uint8),
        
        # 方案5: 紫红系
        np.array([
            [255, 0, 255],    # 品红
            [128, 0, 128],    # 紫色
            [255, 0, 0],      # 蓝色
            [200, 0, 200],    # 深品红
            [255, 100, 255],  # 粉红
            [0, 0, 255]       # 红色
        ], dtype=np.uint8),
        
        # 方案6: 混合系
        np.array([
            [0, 255, 255],    # 黄色
            [255, 0, 255],    # 品红
            [255, 255, 0],    # 青色
            [0, 0, 255],      # 红色
            [255, 0, 0],      # 蓝色
            [0, 255, 0]       # 绿色
        ], dtype=np.uint8)
    ]
    
    return color_schemes


def create_popart_grid(image_path, output_path):
    """
    创建Popart风格的网格图像
    
    Args:
        image_path: 输入图像路径
        output_path: 输出图像路径
    """
    print(f"读取图像: {image_path}")
    # 读取原始图像
    original_image = cv2.imread(image_path)
    if original_image is None:
        raise ValueError(f"无法读取图像: {image_path}")
    
    print(f"原始图像尺寸: {original_image.shape}")
    
    # 调整图像大小以加快处理速度（可选）
    height, width = original_image.shape[:2]
    max_size = 400
    if max(height, width) > max_size:
        scale = max_size / max(height, width)
        new_width = int(width * scale)
        new_height = int(height * scale)
        image = cv2.resize(original_image, (new_width, new_height))
        print(f"调整图像尺寸为: {image.shape}")
    else:
        image = original_image.copy()
    
    print("提取主要颜色...")
    # 找到图像中最重要的6种颜色
    dominant_colors, labels = find_dominant_colors(image, k=6)
    print(f"找到6种主要颜色: {dominant_colors}")
    
    # 生成6组Popart配色方案
    color_schemes = generate_popart_colors()
    
    print("生成6个Popart风格变体...")
    # 创建6个不同配色的变体
    variants = []
    for i, colors in enumerate(color_schemes):
        print(f"  生成变体 {i+1}/6...")
        variant = create_popart_variant(image, dominant_colors, colors)
        variants.append(variant)
    
    print("拼接图像...")
    # 拼接成2x3网格 (2行3列)
    row1 = np.hstack([variants[0], variants[1], variants[2]])
    row2 = np.hstack([variants[3], variants[4], variants[5]])
    popart_grid = np.vstack([row1, row2])
    
    # 保存结果
    print(f"保存结果到: {output_path}")
    cv2.imwrite(output_path, popart_grid)
    print("完成！")
    
    return popart_grid


def main():
    """主函数"""
    # 输入和输出路径
    input_path = "opencv/samples/data/baboon.jpg"
    output_path = "baboon_popart.png"
    
    # 检查输入文件是否存在
    if not os.path.exists(input_path):
        print(f"错误: 找不到输入图像 {input_path}")
        return
    
    # 生成Popart风格图像
    try:
        create_popart_grid(input_path, output_path)
        print(f"\n✓ Popart风格图像已生成: {output_path}")
        print(f"✓ 图像格式: PNG")
        print(f"✓ 包含6个不同配色的变体")
    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
