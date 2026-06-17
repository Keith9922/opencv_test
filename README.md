# OpenCV 图像处理项目集

这个仓库包含了多个基于OpenCV的计算机视觉项目，展示了不同的图像处理技术和应用。

## 项目列表

### 1. 数独识别与求解系统

位于 [opencv_test1](./opencv_test1) 目录中，这是一个基于 OpenCV 和 Tesseract OCR 的自动数独识别与求解工具。它能够从图像中提取数独谜题并自动求解。

**主要功能：**
- 自动检测数独网格并进行透视矫正
- 智能去除网格线，提高识别准确率
- 基于 Tesseract OCR 的数字识别（多模式尝试）
- 递归回溯算法求解数独
- 完整的中间处理可视化

**技术栈：** Python, OpenCV, Tesseract OCR, NumPy

### 2. 扑克牌自动识别与洗牌

位于 [opencv_test2](./opencv_test2) 目录中，该项目使用霍夫直线检测从一张铺满扑克牌的照片中自动定位并提取 15 张卡牌，再随机洗牌重新排列成 5×3 矩阵。提供 simple / 基础 / advanced 三个版本。

**主要功能：**
- 霍夫直线检测自动定位卡牌边界（区分水平线 / 垂直线）
- 智能合并相近平行线、补全缺失网格线，适应不规则排列
- 边缘优化：自适应阈值 + 形态学去噪 + 轮廓裁剪
- 标准化尺寸（200×280）后排列成 5×3 矩阵

**技术栈：** Python, OpenCV, NumPy

### 3. Popart风格照片生成器

位于 [opencv_test4](./opencv_test4) 目录中，该项目可以将普通照片转换为Andy Warhol风格的波普艺术作品，生成2x3网格的多彩变体图像。

**主要功能：**
- 使用K-means聚类算法提取图像主色
- 6种预设的波普艺术风格配色方案
- 保持图像结构的同时替换颜色
- 生成2x3网格布局的组合图像

**技术栈：** Python, OpenCV, NumPy

## 目录结构

```
.
├── opencv_test1/           # 数独识别与求解系统
│   ├── sudoku-solver.py    # 主程序
│   ├── opencv/samples/data/# 仅保留样例图 (sudoku.png)
│   ├── output_*.jpg        # 处理过程中的输出图像
│   └── README.md           # 项目详细说明
├── opencv_test2/           # 扑克牌自动识别与洗牌
│   ├── card_shuffle*.py    # 主程序 (simple / 基础 / advanced)
│   ├── opencv/samples/data/# 仅保留样例图 (cards.png)
│   ├── extracted_cards/    # 提取出的 15 张卡牌
│   └── USAGE.txt           # 使用说明
├── opencv_test4/           # Popart风格照片生成器
│   ├── popart_generator.py # 主程序
│   ├── opencv/samples/data/# 仅保留样例图 (baboon.jpg)
│   ├── baboon_popart.png   # 输出结果示例
│   └── README.md           # 项目详细说明
└── README.md               # 本文件
```

## 环境依赖

所有项目都需要以下依赖项：

- Python 3.x
- OpenCV (`opencv-python`)
- NumPy

部分项目还需要额外的依赖：

- Tesseract OCR (用于数独识别项目)

安装命令：

```bash
# 安装基本依赖
pip install opencv-python numpy

# 安装OCR依赖（仅限数独项目）
pip install pytesseract

# 在macOS上安装Tesseract（可选）
brew install tesseract
```

## 运行项目

进入相应的项目目录并运行主程序：

```bash
# 运行数独识别与求解系统
cd opencv_test1
python sudoku-solver.py

# 运行扑克牌自动识别与洗牌
cd opencv_test2
python card_shuffle_advanced.py   # 详见 USAGE.txt

# 运行Popart风格照片生成器
cd opencv_test4
python popart_generator.py
```

## 许可证

本项目仅供学习和研究使用。
