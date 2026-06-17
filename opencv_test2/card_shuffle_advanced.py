#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
自动洗牌程序 - 高级版
使用霍夫直线检测和网格拟合来准确识别卡牌
"""

import cv2
import numpy as np
import random
import os


def detect_card_grid_lines(image_path, debug=False):
    """
    使用霍夫直线检测找出卡牌网格的边界线
    """
    print("步骤1: 加载图像并进行预处理...")
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"无法读取图像: {image_path}")
    
    h, w = img.shape[:2]
    print(f"图像尺寸: {w}x{h}")
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 使用双边滤波保留边缘
    filtered = cv2.bilateralFilter(gray, 9, 75, 75)
    
    # 使用Canny边缘检测
    edges = cv2.Canny(filtered, 30, 100, apertureSize=3)
    
    if debug:
        cv2.imwrite('debug_edges.png', edges)
        print("调试: 边缘图已保存到 debug_edges.png")
    
    print("步骤2: 使用霍夫直线检测...")
    # 霍夫直线检测
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=80, 
                            minLineLength=50, maxLineGap=20)
    
    if lines is None:
        print("警告: 未检测到直线，使用备用方案...")
        return None
    
    print(f"检测到 {len(lines)} 条直线")
    
    # 分类直线：水平和垂直
    horizontal_lines = []
    vertical_lines = []
    
    for line in lines:
        x1, y1, x2, y2 = line[0]
        angle = np.abs(np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi)
        
        # 水平线 (角度接近0或180)
        if angle < 15 or angle > 165:
            horizontal_lines.append((x1, y1, x2, y2))
        # 垂直线 (角度接近90)
        elif 75 < angle < 105:
            vertical_lines.append((x1, y1, x2, y2))
    
    print(f"水平线: {len(horizontal_lines)} 条, 垂直线: {len(vertical_lines)} 条")
    
    if debug:
        debug_img = img.copy()
        for x1, y1, x2, y2 in horizontal_lines:
            cv2.line(debug_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        for x1, y1, x2, y2 in vertical_lines:
            cv2.line(debug_img, (x1, y1), (x2, y2), (255, 0, 0), 2)
        cv2.imwrite('debug_lines.png', debug_img)
        print("调试: 直线检测结果已保存到 debug_lines.png")
    
    return horizontal_lines, vertical_lines, img


def merge_close_lines(lines, threshold, is_horizontal=True):
    """
    合并距离接近的平行线
    """
    if not lines:
        return []
    
    # 对于水平线，按y坐标排序；垂直线按x坐标排序
    if is_horizontal:
        # 计算每条线的平均y坐标
        lines_with_pos = [(line, (line[1] + line[3]) / 2) for line in lines]
    else:
        # 计算每条线的平均x坐标
        lines_with_pos = [(line, (line[0] + line[2]) / 2) for line in lines]
    
    lines_with_pos.sort(key=lambda x: x[1])
    
    merged = []
    current_group = [lines_with_pos[0]]
    
    for i in range(1, len(lines_with_pos)):
        if lines_with_pos[i][1] - current_group[-1][1] < threshold:
            current_group.append(lines_with_pos[i])
        else:
            # 计算当前组的平均线
            avg_line = merge_line_group(current_group, is_horizontal)
            merged.append(avg_line)
            current_group = [lines_with_pos[i]]
    
    # 添加最后一组
    if current_group:
        avg_line = merge_line_group(current_group, is_horizontal)
        merged.append(avg_line)
    
    return merged


def merge_line_group(line_group, is_horizontal):
    """
    合并一组线为平均线
    """
    lines = [item[0] for item in line_group]
    
    if is_horizontal:
        # 水平线：取y坐标平均值，x取最小和最大
        avg_y = int(np.mean([((y1 + y2) / 2) for x1, y1, x2, y2 in lines]))
        min_x = int(min([min(x1, x2) for x1, y1, x2, y2 in lines]))
        max_x = int(max([max(x1, x2) for x1, y1, x2, y2 in lines]))
        return (min_x, avg_y, max_x, avg_y)
    else:
        # 垂直线：取x坐标平均值，y取最小和最大
        avg_x = int(np.mean([((x1 + x2) / 2) for x1, y1, x2, y2 in lines]))
        min_y = int(min([min(y1, y2) for x1, y1, x2, y2 in lines]))
        max_y = int(max([max(y1, y2) for x1, y1, x2, y2 in lines]))
        return (avg_x, min_y, avg_x, max_y)


def fit_grid(horizontal_lines, vertical_lines, img_shape, expected_rows=3, expected_cols=5):
    """
    根据检测到的直线拟合3×5网格
    """
    print("步骤3: 拟合卡牌网格...")
    h, w = img_shape[:2]
    
    # 合并接近的线
    h_merged = merge_close_lines(horizontal_lines, threshold=30, is_horizontal=True)
    v_merged = merge_close_lines(vertical_lines, threshold=30, is_horizontal=False)
    
    print(f"合并后: 水平线 {len(h_merged)} 条, 垂直线 {len(v_merged)} 条")
    
    # 提取y坐标和x坐标
    h_positions = sorted([((y1 + y2) / 2) for x1, y1, x2, y2 in h_merged])
    v_positions = sorted([((x1 + x2) / 2) for x1, y1, x2, y2 in v_merged])
    
    # 如果检测到的线不够，使用均匀分割作为补充
    if len(h_positions) < expected_rows + 1:
        print(f"水平线不足（需要{expected_rows+1}条，只有{len(h_positions)}条），使用均匀分割")
        h_positions = [i * h / expected_rows for i in range(expected_rows + 1)]
    
    if len(v_positions) < expected_cols + 1:
        print(f"垂直线不足（需要{expected_cols+1}条，只有{len(v_positions)}条），使用均匀分割")
        v_positions = [i * w / expected_cols for i in range(expected_cols + 1)]
    
    # 选择最合适的线条作为网格边界
    # 确保我们有4条水平线（3行需要4条边界）和6条垂直线（5列需要6条边界）
    if len(h_positions) > expected_rows + 1:
        # 选择间距最均匀的一组
        h_positions = select_evenly_spaced_lines(h_positions, expected_rows + 1)
    
    if len(v_positions) > expected_cols + 1:
        v_positions = select_evenly_spaced_lines(v_positions, expected_cols + 1)
    
    print(f"最终网格: 水平边界 {h_positions}, 垂直边界 {v_positions}")
    
    return h_positions, v_positions


def select_evenly_spaced_lines(positions, target_count):
    """
    从检测到的线中选择间距最均匀的一组
    """
    if len(positions) == target_count:
        return positions
    
    # 简单策略：保留第一条和最后一条，然后均匀插值
    first = positions[0]
    last = positions[-1]
    
    result = [first + i * (last - first) / (target_count - 1) for i in range(target_count)]
    return result


def extract_cards_from_grid(img, h_positions, v_positions):
    """
    根据网格位置提取卡牌，并进行边缘补全和优化
    """
    print("步骤4: 从网格中提取卡牌...")
    cards = []
    
    rows = len(h_positions) - 1
    cols = len(v_positions) - 1
    
    for i in range(rows):
        for j in range(cols):
            y1 = int(h_positions[i])
            y2 = int(h_positions[i + 1])
            x1 = int(v_positions[j])
            x2 = int(v_positions[j + 1])
            
            # 提取卡牌区域（稍微扩展边界以包含完整卡牌）
            # 向外扩展5像素，但不超出图像边界
            expand = 5
            y1_exp = max(0, y1 - expand)
            y2_exp = min(img.shape[0], y2 + expand)
            x1_exp = max(0, x1 - expand)
            x2_exp = min(img.shape[1], x2 + expand)
            
            card = img[y1_exp:y2_exp, x1_exp:x2_exp].copy()
            
            # 检测并补全卡牌边缘
            card = refine_card_edges(card)
            
            cards.append(card)
            
            print(f"卡牌 {i*cols + j + 1}: 位置({x1}, {y1}) 原始尺寸({x2-x1}x{y2-y1}) 扩展后({card.shape[1]}x{card.shape[0]})")
    
    return cards


def refine_card_edges(card):
    """
    优化卡牌边缘，去除背景干扰
    """
    # 转换为灰度
    gray = cv2.cvtColor(card, cv2.COLOR_BGR2GRAY)
    
    # 使用自适应阈值找出卡牌主体
    binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 11, 2)
    
    # 形态学操作，连接断开的边缘
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
    
    # 查找最大轮廓（应该是卡牌）
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        # 找到最大轮廓
        max_contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(max_contour)
        
        # 只有当轮廓足够大时才进行处理
        if area > card.shape[0] * card.shape[1] * 0.3:
            # 获取轮廓的外接矩形
            x, y, w, h = cv2.boundingRect(max_contour)
            
            # 裁剪到轮廓区域
            card = card[y:y+h, x:x+w]
    
    return card


def standardize_cards(cards, target_size=(200, 280)):
    """
    标准化卡牌尺寸
    """
    print(f"步骤5: 标准化卡牌尺寸到 {target_size[0]}x{target_size[1]}...")
    standardized = []
    
    for card in cards:
        resized = cv2.resize(card, target_size, interpolation=cv2.INTER_LANCZOS4)
        standardized.append(resized)
    
    return standardized


def arrange_cards_in_matrix(cards, rows=5, cols=3, spacing=20, background_color=(50, 120, 50)):
    """
    将卡牌按照矩阵排列（5行×3列）
    """
    print(f"步骤6: 将卡牌排列成 {rows}×{cols} 矩阵...")
    
    if not cards:
        raise ValueError("没有卡牌可以排列")
    
    card_h, card_w = cards[0].shape[:2]
    
    # 计算输出图像大小
    output_w = cols * card_w + (cols + 1) * spacing
    output_h = rows * card_h + (rows + 1) * spacing
    
    # 创建输出图像（绿色背景）
    result = np.full((output_h, output_w, 3), background_color, dtype=np.uint8)
    
    # 放置卡牌
    for idx, card in enumerate(cards):
        row = idx // cols
        col = idx % cols
        
        y = spacing + row * (card_h + spacing)
        x = spacing + col * (card_w + spacing)
        
        result[y:y+card_h, x:x+card_w] = card
    
    return result


def main():
    """
    主程序
    """
    print("=" * 60)
    print("自动洗牌程序 - 高级版（基于霍夫直线检测）")
    print("=" * 60)
    
    image_path = 'opencv/samples/data/cards.png'
    
    # 检测网格线
    result = detect_card_grid_lines(image_path, debug=True)
    
    if result is None:
        print("直线检测失败，使用备用方案（均匀网格分割）...")
        img = cv2.imread(image_path)
        h, w = img.shape[:2]
        h_positions = [i * h / 3 for i in range(4)]
        v_positions = [i * w / 5 for i in range(6)]
    else:
        horizontal_lines, vertical_lines, img = result
        h_positions, v_positions = fit_grid(horizontal_lines, vertical_lines, 
                                            img.shape, expected_rows=3, expected_cols=5)
    
    # 提取卡牌
    cards = extract_cards_from_grid(img, h_positions, v_positions)
    print(f"成功提取 {len(cards)} 张卡牌")
    
    # 保存原始提取的卡牌（用于检查）
    print("\n步骤5: 保存原始提取的卡牌...")
    cards_dir = 'extracted_cards'
    if not os.path.exists(cards_dir):
        os.makedirs(cards_dir)
    for idx, card in enumerate(cards, 1):
        cv2.imwrite(f'{cards_dir}/card_{idx:02d}.png', card)
    print(f"原始卡牌已保存到 {cards_dir}/ 目录")
    
    # 随机洗牌
    print("\n步骤6: 随机洗牌...")
    random.shuffle(cards)
    print("洗牌完成！")
    
    # 标准化尺寸
    cards = standardize_cards(cards)
    
    # 排列成5×3矩阵
    result_img = arrange_cards_in_matrix(cards, rows=5, cols=3)
    
    # 保存结果
    output_path = 'cards_arranged_advanced.png'
    cv2.imwrite(output_path, result_img)
    print(f"\n步骤8: 结果已保存到 {output_path}")
    print(f"输出图像尺寸: {result_img.shape[1]}x{result_img.shape[0]}")
    
    print("=" * 60)
    print(f"程序执行完成！共处理 {len(cards)} 张卡牌")
    print(f"调试文件:")
    print(f"  - {cards_dir}/: 提取的原始卡牌")
    print(f"  - debug_edges.png: 边缘检测结果")
    print(f"  - debug_lines.png: 直线检测结果")
    print("=" * 60)


if __name__ == '__main__':
    main()
