#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数独识别与求解系统

功能：
  1. 图像预处理：灰度化、模糊、二值化
  2. 数独网格检测：查找四边形、透视矫正
  3. 网格线去除：形态学操作消除干扰线
  4. 单元格提取：9x9网格划分
  5. 数字识别：OCR识别 (Tesseract)
  6. 求解器：递归回溯算法

工作流程：
  原始图像 → 预处理 → 网格检测 → 透视矫正 → 网格线去除 → 
  单元格提取 → OCR识别 → 数独求解 → 结果可视化

Author: 数独识别团队
Version: 2.0
"""

import cv2
import numpy as np
import os
try:
    import pytesseract
    TESSERACT_AVAILABLE = True
except ImportError:
    pytesseract = None
    TESSERACT_AVAILABLE = False
    print("警告: pytesseract 未安裄，将使用预设数独")



M = 9

def puzzle(a):
    """打印数独矩阵"""
    print("\n数独解答结果:")
    print("=" * 37)
    for i in range(M):
        if i % 3 == 0 and i != 0:
            print("-" * 37)
        for j in range(M):
            if j % 3 == 0 and j != 0:
                print("|", end=" ")
            print(a[i][j], end=" ")
        print()
    print("=" * 37)

def solve(grid, row, col, num):
    """检查数字是否可以放置在指定位置"""
    for x in range(9):
        if grid[row][x] == num:
            return False
    for x in range(9):
        if grid[x][col] == num:
            return False
    startRow = row - row % 3
    startCol = col - col % 3
    for i in range(3):
        for j in range(3):
            if grid[i + startRow][j + startCol] == num:
                return False
    return True

def Suduko(grid, row, col):
    """递归求解数独"""
    if (row == M - 1 and col == M):
        return True
    if col == M:
        row += 1
        col = 0
    if grid[row][col] > 0:
        return Suduko(grid, row, col + 1)
    for num in range(1, M + 1, 1):
        if solve(grid, row, col, num):
            grid[row][col] = num
            if Suduko(grid, row, col + 1):
                return True
        grid[row][col] = 0
    return False

def preprocess_image(image_path):
    """
    数独图像预处理
    
    处理流程：
      1. 读取原始图像
      2. 转换为灰度图
      3. 高斯模糊去噪
      4. 自适应阈值二值化
    
    Args:
        image_path (str): 数独图像路径
    
    Returns:
        tuple: (原始嚾像, 二值化嚾像)
    """
    # 读取图像
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"无法读取图像: {image_path}")
    
    # 转换为灰度图
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 高斯模糊去噪
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # 自适应阈值二值化
    thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY_INV, 11, 2)
    
    # 保存中间处理图像
    cv2.imwrite('output_1_original.jpg', img)
    cv2.imwrite('output_2_gray.jpg', gray)
    cv2.imwrite('output_3_blurred.jpg', blurred)
    cv2.imwrite('output_4_threshold.jpg', thresh)
    
    print("  → 已保存: output_1_original.jpg (原始图像)")
    print("  → 已保存: output_2_gray.jpg (灰度图)")
    print("  → 已保存: output_3_blurred.jpg (模糊处理)")
    print("  → 已保存: output_4_threshold.jpg (二值化)")
    
    return img, thresh  # 返回原始二值化图像

def order_points(pts):
    """
    对四个顶点进行排序：左上、右上、右下、左下
    """
    rect = np.zeros((4, 2), dtype="float32")
    
    # 左上角的点有最小的和，右下角的点有最大的和
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    
    # 右上角的点有最小的差值，左下角的点有最大的差值
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    
    return rect

def four_point_transform(image, pts):
    """
    对图像进行透视变换，将四边形区域矫正为正方形
    """
    # 获取排序后的坐标点
    rect = order_points(pts)
    (tl, tr, br, bl) = rect
    
    # 计算新图像的宽度
    widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
    widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
    maxWidth = max(int(widthA), int(widthB))
    
    # 计算新图像的高度
    heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
    heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
    maxHeight = max(int(heightA), int(heightB))
    
    # 使用最大边长作为正方形的边长
    size = max(maxWidth, maxHeight)
    
    # 目标点（正方形的四个角）
    dst = np.array([
        [0, 0],
        [size - 1, 0],
        [size - 1, size - 1],
        [0, size - 1]
    ], dtype="float32")
    
    # 计算透视变换矩阵
    M = cv2.getPerspectiveTransform(rect, dst)
    
    # 应用透视变换
    warped = cv2.warpPerspective(image, M, (size, size))
    
    return warped

def find_sudoku_grid(thresh, original_img):
    """
    数独网格检测与透视变换矫正
    
    处理流程：
      1. 查找图像中最大的四边形轮廓（数独网格）
      2. 对图像进行透视变换以矫正不规则多边形
      3. 使用形态学操作去除网格线（防止干扰细笔画数字识别）
    
    Args:
        thresh: 二值化图像
        original_img: 原始彩色图像
    
    Returns:
        tuple: (矫正后去除网格线的二值化图像, 边界轮廓)
    """
    # 查找轮廓
    contours, _ = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # 找到最大的轮廓（应该是数独网格）
    max_area = 0
    best_cnt = None
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area > 10000:  # 过滤掉太小的轮廓
            # 近似多边形
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
            
            # 如果是四边形且面积最大
            if len(approx) == 4 and area > max_area:
                max_area = area
                best_cnt = approx
    
    if best_cnt is None:
        # 如果没找到四边形，使用最大轮廓的边界矩形
        best_cnt = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(best_cnt)
        best_cnt = np.array([[[x, y]], [[x+w, y]], [[x+w, y+h]], [[x, y+h]]])
    
    # 在原图上绘制检测到的四个顶点
    img_with_corners = original_img.copy()
    cv2.drawContours(img_with_corners, [best_cnt], -1, (0, 255, 0), 3)
    
    # 标记四个顶点
    for i, point in enumerate(best_cnt.reshape(4, 2)):
        cv2.circle(img_with_corners, tuple(point.astype(int)), 10, (0, 0, 255), -1)
        cv2.putText(img_with_corners, str(i+1), tuple(point.astype(int)), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
    
    cv2.imwrite('output_5_grid_detected.jpg', img_with_corners)
    print("  → 已保存: output_5_grid_detected.jpg (网格检测 - 四个顶点标记)")
    
    # 对原始灰度图和二值化图都进行透视变换
    gray = cv2.cvtColor(original_img, cv2.COLOR_BGR2GRAY)
    
    # 透视变换矫正数独区域
    warped_gray = four_point_transform(gray, best_cnt.reshape(4, 2))
    warped_thresh = four_point_transform(thresh, best_cnt.reshape(4, 2))
    
    # 保存矫正前后的对比
    cv2.imwrite('output_5a_before_warp.jpg', thresh)
    cv2.imwrite('output_5b_after_warp.jpg', warped_thresh)
    print("  → 已保存: output_5a_before_warp.jpg (透视变换前)")
    print("  → 已保存: output_5b_after_warp.jpg (透视变换后 - 矫正为正方形)")
    
    cv2.imwrite('output_6_sudoku_region.jpg', warped_thresh)
    print("  → 已保存: output_6_sudoku_region.jpg (数独区域 - 已矫正)")
    
    # 【新增】去除网格线 - 使用形态学操作
    # 水平方向腐蚀消除竖线，竖方向腐蚀消除横线
    h, w = warped_thresh.shape
    
    # 创建水平和竖直的结构元素
    horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (w // 10, 1))
    vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, h // 10))
    
    # 检测网格线
    horizontal_lines = cv2.morphologyEx(warped_thresh, cv2.MORPH_OPEN, horizontal_kernel)
    vertical_lines = cv2.morphologyEx(warped_thresh, cv2.MORPH_OPEN, vertical_kernel)
    
    # 合并网格线
    grid_lines = cv2.add(horizontal_lines, vertical_lines)
    
    # 从原图中减去网格线
    warped_thresh_no_grid = cv2.subtract(warped_thresh, grid_lines)
    
    cv2.imwrite('output_6a_sudoku_no_grid.jpg', warped_thresh_no_grid)
    print("  → 已保存: output_6a_sudoku_no_grid.jpg (去除网格线)")
    
    # 使用去网格的版本
    warped_thresh = warped_thresh_no_grid
    
    # 返回矫正后的二值化图像
    return warped_thresh, best_cnt

def extract_cells(sudoku_region):
    """
    提取9x9单元格
    返回：单元格列表
    """
    cells = []
    h, w = sudoku_region.shape
    cell_h = h // 9
    cell_w = w // 9
    
    # 创建一个可视化图像，显示网格划分
    grid_visual = cv2.cvtColor(sudoku_region.copy(), cv2.COLOR_GRAY2BGR)
    
    print(f"  数独区域尺寸: {w}x{h}, 单元格尺寸: {cell_w}x{cell_h}")
    
    for i in range(9):
        row = []
        for j in range(9):
            # 提取单元格,边距减小以避免裁掉数字
            margin = 2  # 从5减小到2
            cell = sudoku_region[
                i*cell_h+margin:(i+1)*cell_h-margin,
                j*cell_w+margin:(j+1)*cell_w-margin
            ]
            
            # 保存每个单元格用于调试
            if i < 3 and j < 3:  # 只保存前几个作为示例
                cv2.imwrite(f'cell_{i}_{j}.jpg', cell)
            
            row.append(cell)
            
            # 在可视化图上绘制网格线
            cv2.rectangle(grid_visual, 
                         (j*cell_w, i*cell_h), 
                         ((j+1)*cell_w, (i+1)*cell_h), 
                         (0, 255, 0), 1)
        cells.append(row)
    
    # 保存网格划分可视化
    cv2.imwrite('output_7_grid_cells.jpg', grid_visual)
    print("  → 已保存: output_7_grid_cells.jpg (单元格划分)")
    print("  → 已保存: cell_0_0.jpg 到 cell_2_2.jpg (前9个单元格示例)")
    
    return cells



def _preprocess_cell(cell, strong=False):
    """预处理单元格图像"""
    processed = cell.copy()
    kernel = np.ones((2, 2), np.uint8)
    processed = cv2.morphologyEx(processed, cv2.MORPH_OPEN, kernel, iterations=1)
    processed = cv2.medianBlur(processed, 3)
    _, processed = cv2.threshold(processed, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    iterations = 3 if strong else 1
    processed = cv2.dilate(processed, kernel_dilate, iterations=iterations)
    processed = cv2.medianBlur(processed, 3)
    
    h, w = processed.shape
    target_size = 50
    if h < target_size or w < target_size:
        scale = max(target_size/h, target_size/w)
        new_h, new_w = int(h * scale), int(w * scale)
        processed = cv2.resize(processed, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    
    return cv2.copyMakeBorder(processed, 15, 15, 15, 15, cv2.BORDER_CONSTANT, value=0)

def _ocr_recognize(processed_cell, psm_mode='10'):
    """使用Tesseract识别数字"""
    if not TESSERACT_AVAILABLE:
        return 0
    
    custom_config = f'--oem 3 --psm {psm_mode} -c tessedit_char_whitelist=123456789'
    text = pytesseract.image_to_string(processed_cell, config=custom_config)
    text = text.strip().replace(' ', '').replace('\n', '')
    
    if text and text.isdigit() and 1 <= int(text[0]) <= 9:
        return int(text[0])
    return 0

def recognize_digit(cell):
    """
    识别单元格中的数字
    返回: 0-9的数字，0表示空格
    """
    if cell.size == 0:
        return 0
    
    white_pixels = np.sum(cell == 255)
    white_ratio = white_pixels / cell.size
    
    if white_ratio < 0.03 or white_ratio > 0.7:
        return 0
    
    contours, _ = cv2.findContours(cell.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) == 0:
        return 0
    
    max_cnt = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(max_cnt)
    
    if area < 40:
        return 0
    
    x, y, w, h = cv2.boundingRect(max_cnt)
    rect_area = w * h
    
    if rect_area > 0 and area / rect_area < 0.2:
        return 0
    
    if w > 0 and h > 0 and max(w, h) / min(w, h) > 5:
        return 0
    
    cell_h, cell_w = cell.shape
    if cell_h > 0 and cell_w > 0 and min(w / cell_w, h / cell_h) < 0.2:
        return 0
    
    if not TESSERACT_AVAILABLE:
        return 0
    
    try:
        processed_cell = _preprocess_cell(cell, strong=False)
        
        result = _ocr_recognize(processed_cell, '10')
        if result:
            return result
        
        result = _ocr_recognize(processed_cell, '13')
        if result:
            return result
        
        processed_cell_strong = _preprocess_cell(cell, strong=True)
        result = _ocr_recognize(processed_cell_strong, '10')
        if result:
            return result
            
    except Exception:
        pass
    
    return 0

def recognize_grid_from_cells(cells):
    """
    从提取的单元格中识别数独网格
    返回: 9x9的数独数组
    """
    grid = []
    recognized_count = 0
    recognition_details = []  # 保存识别详情用于调试
    
    print("\n开始识别数独数字...")
    for i in range(9):
        row = []
        for j in range(9):
            digit = recognize_digit(cells[i][j])
            row.append(digit)
            if digit > 0:
                recognized_count += 1
                recognition_details.append(f"[{i},{j}] = {digit}")
        grid.append(row)
    
    print(f"✓ 识别到 {recognized_count} 个数字")
    if recognized_count > 0:
        print("识别详情:")
        for detail in recognition_details:
            print(f"  {detail}")
    
    # 如果识别到的数字太少，可能是识别失败
    if recognized_count < 17:
        print("⚠ 警告: 识别到的数字太少，可能识别不准确")
        if not TESSERACT_AVAILABLE:
            print("提示: 需要安装tesseract-ocr才能进行数字识别")
            print("macOS安装方法: brew install tesseract")
            print("使用预设数独题目作为示例...")
            return manual_input_grid()
    
    return grid

def save_recognition_result(sudoku_region, grid):
    """
    保存识别结果的可视化
    """
    # 创建带有识别结果的图像
    h, w = sudoku_region.shape
    cell_h = h // 9
    cell_w = w // 9
    
    result_img = cv2.cvtColor(sudoku_region.copy(), cv2.COLOR_GRAY2BGR)
    
    for i in range(9):
        for j in range(9):
            if grid[i][j] > 0:
                # 在单元格中央标记识别到的数字
                center_x = j * cell_w + cell_w // 2
                center_y = i * cell_h + cell_h // 2
                cv2.putText(result_img, str(grid[i][j]), 
                           (center_x - 10, center_y + 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    
    cv2.imwrite('output_10_recognition_result.jpg', result_img)
    print("  → 已保存: output_10_recognition_result.jpg (识别结果可视化)")

def manual_input_grid():
    """
    手动输入数独网格(备用方案)
    """
    # 使用一个经典的有效数独题目进行测试
    grid = [
        [5, 3, 0, 0, 7, 0, 0, 0, 0],
        [6, 0, 0, 1, 9, 5, 0, 0, 0],
        [0, 9, 8, 0, 0, 0, 0, 6, 0],
        [8, 0, 0, 0, 6, 0, 0, 0, 3],
        [4, 0, 0, 8, 0, 3, 0, 0, 1],
        [7, 0, 0, 0, 2, 0, 0, 0, 6],
        [0, 6, 0, 0, 0, 0, 2, 8, 0],
        [0, 0, 0, 4, 1, 9, 0, 0, 5],
        [0, 0, 0, 0, 8, 0, 0, 7, 9]
    ]
    
    return grid

def recognize_sudoku_from_image(image_path):
    """从图片识别数独"""
    try:
        print(f"\n正在处理图片: {image_path}")
        print("\n【步骤1: 图像预处理】")
        
        # 图像预处理
        original, thresh = preprocess_image(image_path)
        print("✓ 图像预处理完成\n")
        
        print("【步骤2: 检测数独网格】")
        # 检测数独网格
        sudoku_region, bounds = find_sudoku_grid(thresh, original)
        print("✓ 数独网格检测完成\n")
        
        print("【步骤3: 提取单元格】")
        # 提取单元格
        cells = extract_cells(sudoku_region)
        print("✓ 单元格提取完成\n")
        
        print("【步骤4: 数字识别】")
        # 使用OCR识别数字
        grid = recognize_grid_from_cells(cells)
        
        # 保存识别结果的可视化
        save_recognition_result(sudoku_region, grid)
        
        print("\n所有中间处理图片已保存到当前目录！")
        print("可以查看以下文件检查处理过程：")
        print("  1. output_1_original.jpg - 原始图像")
        print("  2. output_2_gray.jpg - 灰度转换")
        print("  3. output_3_blurred.jpg - 高斯模糊")
        print("  4. output_4_threshold.jpg - 二值化")
        print("  5. output_5_grid_detected.jpg - 网格检测")
        print("  6. output_6_sudoku_region.jpg - 数独区域")
        print("  7. output_7_grid_cells.jpg - 单元格划分")
        print("  8-9. output_8_*.jpg - 示例单元格")
        
        return grid
        
    except Exception as e:
        print(f"图像处理出错: {e}")
        print("使用预设数独题目...")
        return manual_input_grid()

def main():
    """主函数"""
    # 图片路径
    image_path = "opencv/samples/data/sudoku.png"
    
    # 检查文件是否存在
    if not os.path.exists(image_path):
        print(f"错误: 找不到文件 {image_path}")
        return
    
    print("="*50)
    print("数独识别与求解程序")
    print("="*50)
    
    # 从图片识别数独
    grid = recognize_sudoku_from_image(image_path)
    
    # 打印原始数独
    print("\n原始数独题目:")
    print("=" * 37)
    for i in range(9):
        if i % 3 == 0 and i != 0:
            print("-" * 37)
        for j in range(9):
            if j % 3 == 0 and j != 0:
                print("|", end=" ")
            if grid[i][j] == 0:
                print(".", end=" ")
            else:
                print(grid[i][j], end=" ")
        print()
    print("=" * 37)
    
    # 求解数独
    print("\n正在求解数独...")
    if Suduko(grid, 0, 0):
        puzzle(grid)
        print("\n✓ 求解成功!")
    else:
        print("\n✗ 无解")

if __name__ == "__main__":
    main()