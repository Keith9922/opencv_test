# Popart风格照片生成器

将普通照片转换为Andy Warhol风格的波普艺术作品，生成2x3网格的多彩变体图像。

## 目录
- [原理说明](#原理说明)
- [运行方法](#运行方法)
- [效果展示](#效果展示)
- [技术栈](#技术栈)

## 原理说明

本项目基于**K-means聚类算法**实现颜色风格化：

1. **颜色提取**：使用K-means将原始图像的所有像素聚类为6种主要颜色，提取图像的颜色骨架
2. **配色方案**：预设6组波普艺术风格的鲜艳配色方案（红、蓝、绿、黄、紫红、混合）
3. **颜色映射**：将原始6种主色替换为新配色方案中对应的6种颜色，保留图像结构
4. **网格拼接**：生成6个不同配色变体并拼接为2行3列的网格图像

**核心算法**：
```
K-means聚类 → 提取主色 → 颜色替换 → 图像拼接
```

该方法使用OpenCV的`cv2.kmeans()`函数进行颜色聚类，通过控制聚类数量(k=6)和迭代参数确保颜色提取准确性。

### 关键代码展示

**1. 提取图像主色（K-means聚类）**
```python
def find_dominant_colors(image, k=6):
    # 将图像重塑为二维数组(每行一个像素)
    pixels = image.reshape((-1, 3))
    pixels = np.float32(pixels)
    
    # K-means聚类参数：最大迭代100次，精度0.2
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
    _, labels, centers = cv2.kmeans(pixels, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
    
    # 返回6个聚类中心颜色
    return np.uint8(centers), labels
```

**2. 颜色替换（创建波普风格）**
```python
def create_popart_variant(image, original_colors, variant_colors):
    pixels = image.reshape((-1, 3))
    pixels = np.float32(pixels)
    
    # 将每个像素分类到最接近的原始颜色
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)
    _, labels, _ = cv2.kmeans(pixels, len(original_colors), None, criteria, 10, cv2.KMEANS_PP_CENTERS)
    
    # 用波普配色替换原始颜色
    labels = labels.flatten()
    new_image = variant_colors[labels]  # 索引映射
    return new_image.reshape(image.shape)
```

**3. 图像拼接（2x3网格）**
```python
# 水平拼接每行的3个变体
row1 = np.hstack([variants[0], variants[1], variants[2]])
row2 = np.hstack([variants[3], variants[4], variants[5]])
# 垂直拼接两行
popart_grid = np.vstack([row1, row2])
```

## 运行方法

### 环境要求
- Python 3.x
- OpenCV (`opencv-python`)
- NumPy

### 安装依赖
```bash
pip install opencv-python numpy
```

### 运行程序
```bash
python popart_generator.py
```

### 自定义输入
修改`popart_generator.py`中的路径参数：
```python
input_path = "你的输入图片路径.jpg"
output_path = "输出文件名.png"
```

## 效果展示

### 输入图像
原始狒狒照片（opencv示例图像）：

![输入示例](opencv/samples/data/baboon.jpg)

### 输出结果
生成的2x3波普艺术网格（包含6种配色方案）：

![Popart效果](baboon_popart.png)

**说明**：输出图像包含6个变体
- 第一行：红色系、蓝色系、绿色系
- 第二行：黄色系、紫红系、混合系

每个变体保留原图结构，仅替换颜色为鲜艳的波普风格配色。

## 技术栈
- **OpenCV**：图像处理与K-means聚类
- **NumPy**：数组运算与颜色处理
- **Python 3**：核心开发语言

