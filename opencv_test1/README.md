# 数独识别与求解系统

基于 OpenCV 和 Tesseract OCR 的自动数独识别与求解工具，能够从图像中提取数独谜题并自动求解。

## 目录
- [系统特性](#系统特性)
- [技术原理](#技术原理)
- [环境依赖](#环境依赖)
- [运行方法](#运行方法)
- [处理流程](#处理流程)
- [输出结果](#输出结果)

## 系统特性

✓ 自动检测数独网格并进行透视矫正  
✓ 智能去除网格线，提高识别准确率  
✓ 基于 Tesseract OCR 的数字识别（多模式尝试）  
✓ 递归回溯算法求解数独  
✓ 完整的中间处理可视化

## 技术原理

### 图像处理流程

```
原始图像 → 灰度化 → 高斯模糊 → 自适应二值化 → 网格检测 
→ 透视变换 → 网格线去除 → 单元格提取 → OCR识别 → 数独求解
```

### 核心代码解析

#### 1. 图像预处理
```python
# 灰度化 + 高斯模糊去噪
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blurred = cv2.GaussianBlur(gray, (5, 5), 0)

# 自适应阈值二值化 - 适应不同光照
thresh = cv2.adaptiveThreshold(blurred, 255, 
                               cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, 11, 2)
```

#### 2. 网格检测与透视矫正
```python
# 查找轮廓，定位数独网格
contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, 
                               cv2.CHAIN_APPROX_SIMPLE)

# 找到最大四边形
for cnt in contours:
    peri = cv2.arcLength(cnt, True)
    approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
    if len(approx) == 4:  # 四边形
        best_cnt = approx

# 透视变换矫正为正方形
M = cv2.getPerspectiveTransform(src_points, dst_points)
warped = cv2.warpPerspective(image, M, (size, size))
```

#### 3. 网格线去除（关键优化）
```python
# 创建结构元素检测线条
horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, 
                                             (w // 10, 1))
vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, 
                                           (1, h // 10))

# 形态学开运算提取网格线
horizontal_lines = cv2.morphologyEx(warped, cv2.MORPH_OPEN, 
                                   horizontal_kernel)
vertical_lines = cv2.morphologyEx(warped, cv2.MORPH_OPEN, 
                                 vertical_kernel)

# 从原图减去网格线
grid_lines = cv2.add(horizontal_lines, vertical_lines)
warped_no_grid = cv2.subtract(warped, grid_lines)
```

#### 4. OCR 数字识别
```python
# 预处理单元格：二值化 + 膨胀
processed = cv2.threshold(cell, 0, 255, 
                         cv2.THRESH_BINARY + cv2.THRESH_OTSU)
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
processed = cv2.dilate(processed, kernel, iterations=1)

# Tesseract 识别（多模式尝试）
config = '--oem 3 --psm 10 -c tessedit_char_whitelist=123456789'
text = pytesseract.image_to_string(processed, config=config)
```

#### 5. 数独求解（递归回溯）
```python
def Suduko(grid, row, col):
    if row == 8 and col == 9:
        return True  # 求解完成
    if col == 9:
        row, col = row + 1, 0
    if grid[row][col] > 0:
        return Suduko(grid, row, col + 1)  # 跳过已填数字
    
    for num in range(1, 10):
        if solve(grid, row, col, num):  # 验证是否合法
            grid[row][col] = num
            if Suduko(grid, row, col + 1):
                return True
            grid[row][col] = 0  # 回溯
    return False
```

## 环境依赖

```bash
# 安装 Python 依赖
pip install opencv-python numpy pytesseract

# 安装 Tesseract OCR (macOS)
brew install tesseract
```

## 运行方法

```bash
python3 sudoku-solver.py
```

默认处理图像：`opencv/samples/data/sudoku.png`

## 处理流程

### 1. 原始图像
![原始图像](output_1_original.jpg)

### 2. 图像预处理
灰度化 → 高斯模糊 → 自适应二值化

![二值化](output_4_threshold.jpg)

### 3. 网格检测与透视矫正
检测四边形轮廓，标记四个顶点，进行透视变换

![网格检测](output_5_grid_detected.jpg)

透视矫正前后对比：

![矫正后](output_5b_after_warp.jpg)

### 4. 去除网格线
使用形态学操作消除网格线，保护细笔画数字

![去除网格线](output_6a_sudoku_no_grid.jpg)

### 5. 单元格划分
9x9 网格划分

![单元格划分](output_7_grid_cells.jpg)

### 6. OCR识别结果
识别数字并标注在原图上

![识别结果](output_10_recognition_result.jpg)

## 输出结果

**终端输出示例：**
```
开始识别数独数字...
✓ 识别到 30 个数字

原始数独题目:
=====================================
5 3 . | . 7 . | . . .
6 . . | 1 9 5 | . . .
. 9 8 | . . . | . 6 .
-------------------------------------
8 . . | . 6 . | . . 3
4 . . | 8 . 3 | . . 1
7 . . | . 2 . | . . 6
-------------------------------------
. 6 . | . . . | 2 8 .
. . . | 4 1 9 | . . 5
. . . | . 8 . | . 7 9
=====================================

数独解答结果:
=====================================
5 3 4 | 6 7 8 | 9 1 2
6 7 2 | 1 9 5 | 3 4 8
1 9 8 | 3 4 2 | 5 6 7
-------------------------------------
8 5 9 | 7 6 1 | 4 2 3
4 2 6 | 8 5 3 | 7 9 1
7 1 3 | 9 2 4 | 8 5 6
-------------------------------------
9 6 1 | 5 3 7 | 2 8 4
2 8 7 | 4 1 9 | 6 3 5
3 4 5 | 2 8 6 | 1 7 9
=====================================
✓ 求解成功!
```

## 项目结构

```
opencv_test3/
├── sudoku-solver.py          # 主程序
├── opencv/samples/data/      # 测试图像
└── output_*.jpg              # 中间处理结果
```

---

**技术栈**: Python, OpenCV, Tesseract OCR, NumPy
