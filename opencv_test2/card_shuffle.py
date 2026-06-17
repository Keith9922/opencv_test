#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
自动洗牌程序
功能：识别cards.png中的15张卡牌，并按5×3矩阵整齐排列输出
"""

import cv2
import numpy as np
import random

def detect_and_extract_cards(image_path):
    """
    检测并提取图片中的所有卡牌
    使用简单的颜色阈值
    
    参数:
        image_path: 图片路径
    
    返回:
        cards: 提取出的卡牌图像列表
    """
    # 读取图片
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"无法读取图片: {image_path}")
    
    print(f"原图尺寸: {img.shape}")
    
    # 转换为灰度图
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 使用高斯模糊
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # 使用自适应阈值 - 更合适处理光照不均匀的情况
    binary = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 21, 5)
    
    # 形态学操作 - 去噪声
    kernel_small = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_small, iterations=2)
    
    # 形态学操作 - 闭运算，填充卡牌内部
    kernel_large = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_large, iterations=3)
    
    # 保存二值化图像
    cv2.imwrite('debug_binary.png', binary)
    
    # 查找轮廓
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    print(f"检测到 {len(contours)} 个轮廓")
    
    # 筛选卡牌轮廓
    cards = []
    card_data = []
    
    # 创建调试图像
    debug_img = img.copy()
    
    for idx, contour in enumerate(contours):
        area = cv2.contourArea(contour)
        x, y, w, h = cv2.boundingRect(contour)
        
        if idx < 20:  # 输出前20个轮廓的信息
            print(f"  轮廓{idx}: 面积={int(area)}, 尺寸={w}x{h}")
        
        # 过滤太小的轮廓 - 卡牌应该至少有一定大小
        if area > 800:  
            # 计算长宽比
            if w > 20 and h > 20:  
                aspect_ratio = max(w, h) / min(w, h)
                
                # 卡牌长宽比通常在1.2-1.7之间
                if 1.0 < aspect_ratio < 2.0:
                    # 绘制矩形框
                    cv2.rectangle(debug_img, (x, y), (x+w, y+h), (0, 255, 0), 2)
                    cv2.putText(debug_img, f"{idx}:{int(area)}", (x, y-5), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)
                    
                    print(f"  ✓ 轮廓{idx}: 面积={int(area)}, 尺寸={w}x{h}, 长宽比={aspect_ratio:.2f}")
                    card_data.append({'contour': contour, 'rect': (x, y, w, h), 'area': area})
    
    print(f"筛选后的卡牌数量: {len(card_data)}")
    
    # 按面积排序，取最大的15个
    card_data.sort(key=lambda x: x['area'], reverse=True)
    
    if len(card_data) > 15:
        card_data = card_data[:15]
    
    # 提取每张卡牌
    for i, data in enumerate(card_data):
        x, y, w, h = data['rect']
        
        # 添加一些边距，但不要超出图像边界
        padding = 5
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(img.shape[1], x + w + padding)
        y2 = min(img.shape[0], y + h + padding)
        
        # 裁剪卡牌
        card = img[y1:y2, x1:x2]
        
        if card.size > 0:
            cards.append(card)
    
    print(f"成功提取 {len(cards)} 张卡牌")
    
    # 保存调试图像
    cv2.imwrite('debug_contours.png', debug_img)
    print(f"调试图像已保存到: debug_contours.png, debug_binary.png")
    
    return cards


def normalize_card_size(cards, target_width=200, target_height=280):
    """
    将所有卡牌标准化到相同尺寸
    
    参数:
        cards: 卡牌图像列表
        target_width: 目标宽度
        target_height: 目标高度
    
    返回:
        normalized_cards: 标准化后的卡牌列表
    """
    normalized_cards = []
    
    for card in cards:
        # 调整大小
        resized = cv2.resize(card, (target_width, target_height))
        normalized_cards.append(resized)
    
    return normalized_cards


def arrange_cards_in_grid(cards, rows=3, cols=5, spacing=20, background_color=(50, 120, 50)):
    """
    将卡牌按网格排列
    
    参数:
        cards: 卡牌图像列表
        rows: 行数
        cols: 列数
        spacing: 卡牌之间的间距
        background_color: 背景颜色（绿色桌面）
    
    返回:
        result: 排列好的图像
    """
    if len(cards) != rows * cols:
        print(f"警告: 卡牌数量({len(cards)})与网格大小({rows}x{cols})不匹配")
    
    # 获取单张卡牌尺寸
    card_height, card_width = cards[0].shape[:2]
    
    # 计算输出图像尺寸
    output_width = cols * card_width + (cols + 1) * spacing
    output_height = rows * card_height + (rows + 1) * spacing
    
    # 创建背景图像
    result = np.full((output_height, output_width, 3), background_color, dtype=np.uint8)
    
    # 将卡牌放置到网格中
    for i in range(min(len(cards), rows * cols)):
        row = i // cols
        col = i % cols
        
        # 计算卡牌位置
        y = spacing + row * (card_height + spacing)
        x = spacing + col * (card_width + spacing)
        
        # 放置卡牌
        result[y:y+card_height, x:x+card_width] = cards[i]
    
    return result


def main():
    """主函数"""
    # 输入图片路径
    input_path = "opencv/samples/data/cards.png"
    
    # 输出图片路径
    output_path = "cards_arranged.png"
    
    print("=" * 50)
    print("自动洗牌程序")
    print("=" * 50)
    
    # 1. 检测并提取卡牌
    print("\n步骤1: 检测并提取卡牌...")
    cards = detect_and_extract_cards(input_path)
    
    if len(cards) == 0:
        print("错误: 未检测到任何卡牌")
        return
    
    # 2. 随机洗牌
    print("\n步骤2: 随机洗牌...")
    random.shuffle(cards)
    print("洗牌完成！")
    
    # 3. 标准化卡牌尺寸
    print("\n步骤3: 标准化卡牌尺寸...")
    normalized_cards = normalize_card_size(cards)
    
    # 4. 按5×3网格排列
    print("\n步骤4: 按5×3网格排列卡牌...")
    result = arrange_cards_in_grid(normalized_cards, rows=3, cols=5)
    
    # 5. 保存结果
    print("\n步骤5: 保存结果...")
    cv2.imwrite(output_path, result)
    print(f"结果已保存到: {output_path}")
    
    print("\n" + "=" * 50)
    print(f"程序执行完成！共处理 {len(cards)} 张卡牌")
    print("=" * 50)


if __name__ == "__main__":
    main()
