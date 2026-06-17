#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
自动洗牌程序 - 简化版
模拟提取15张卡牌（使用图片分块方法）
"""

import cv2
import numpy as np
import random


def extract_cards_by_grid(image_path, rows=3, cols=5):
    """
    通过网格分块的方式提取卡牌
    假设15张卡牌大致均匀分布
    """
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"无法读取图片: {image_path}")
    
    print(f"原图尺寸: {img.shape}")
    h, w = img.shape[:2]
    
    # 计算每个格子的大小
    cell_h = h // rows
    cell_w = w // cols
    
    cards = []
    
    # 提取每个格子的卡牌
    for i in range(rows):
        for j in range(cols):
            y1 = i * cell_h
            y2 = (i + 1) * cell_h if i < rows - 1 else h
            x1 = j * cell_w
            x2 = (j + 1) * cell_w if j < cols - 1 else w
            
            # 裁剪卡牌
            card = img[y1:y2, x1:x2]
            cards.append(card)
    
    return cards


def normalize_card_size(cards, target_width=200, target_height=280):
    """标准化卡牌尺寸"""
    normalized_cards = []
    
    for card in cards:
        resized = cv2.resize(card, (target_width, target_height))
        normalized_cards.append(resized)
    
    return normalized_cards


def arrange_cards_in_grid(cards, rows=3, cols=5, spacing=20, background_color=(50, 120, 50)):
    """将卡牌按网格排列"""
    card_height, card_width = cards[0].shape[:2]
    
    output_width = cols * card_width + (cols + 1) * spacing
    output_height = rows * card_height + (rows + 1) * spacing
    
    result = np.full((output_height, output_width, 3), background_color, dtype=np.uint8)
    
    for i in range(len(cards)):
        row = i // cols
        col = i % cols
        
        y = spacing + row * (card_height + spacing)
        x = spacing + col * (card_width + spacing)
        
        result[y:y+card_height, x:x+card_width] = cards[i]
    
    return result


def main():
    input_path = "opencv/samples/data/cards.png"
    output_path = "cards_arranged_simple.png"
    
    print("=" * 50)
    print("自动洗牌程序 - 简化版")
    print("=" * 50)
    
    # 1. 使用网格方式提取卡牌
    print("\n步骤1: 提取卡牌（网格分块法）...")
    cards = extract_cards_by_grid(input_path, rows=3, cols=5)
    print(f"成功提取 {len(cards)} 张卡牌")
    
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
