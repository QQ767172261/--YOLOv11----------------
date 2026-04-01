![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/4b000e1be63c477baa2dd4dc8aa80993.png)
### 🗑️ 路面垃圾细分类检测数据集
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/6d22a93de7534984a8a0afd326f70fd9.png)

#### 数据集概览

| 属性 | 详细描述 |
| :--- | :--- |
| **数据集名称** | 路面垃圾细分类检测数据集 |
| **图像总数** | 3,321 张 |
| **图像尺寸** | 640 × 640 (固定) |
| **标注格式** | YOLO / PASCAL VOC / COCO |
| **数据集划分** | 训练集 2,661 张 / 验证集 329 张 / 测试集 331 张 |
| **类别数量** | 17 类 |
| **总标注框数** | 约 11,730 个 |

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/93110f35be2d44d4a545b16f3e0e2832.png)
#### 详细类别统计

该数据集针对城市道路、人行道等场景下的常见垃圾进行了细粒度标注。值得注意的是，**Plastic Wrapper**（塑料包装膜）和 **Paper Bag**（纸袋）是主要类别，而 **PaperBag**（疑似标注错误或极小样本）仅有 5 个实例。

| 类别 ID | 英文名称 | 中文名称 | 图像数 | 标注框数 |
| :---: | :--- | :--- | :---: | :---: |
| 0 | Plastic Bottle | 塑料瓶 | 457 | 1,260 |
| 1 | Cans | 易拉罐 | 250 | 686 |
| 2 | Paper Cup | 纸杯 | 221 | 453 |
| 3 | Cardboard | 硬纸板 | 239 | 1,033 |
| 4 | Plastic Bag | 塑料袋 | 253 | 714 |
| 5 | Plastic Wrapper | 塑料包装膜 | 292 | 2,449 |
| 6 | Styrofoam | 泡沫塑料 | 130 | 436 |
| 7 | Glass Bottle | 玻璃瓶 | 281 | 533 |
| 8 | Tetra Pack | 利乐包装 | 645 | 942 |
| 9 | Face Mask | 口罩 | 336 | 977 |
| 10 | Paper Bag | 纸袋 | 504 | 1,579 |
| 11 | Plastic Cup | 塑料杯 | 307 | 536 |
| 12 | Peel | 果皮 | 39 | 164 |
| 13 | Rags | 碎布 | 80 | 145 |
| 14 | Paperboard | 纸板 | 127 | 426 |
| 15 | Pile of Leaves | 落叶堆 | 148 | 392 |
| 16 | PaperBag | 纸袋 | 5 | 5 |

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/6db1694bc6c5452682c1092ec908bb99.png)

### 💻 构建基于 YOLOv11 的道路抛洒物检测系统

主要分为**模型训练**和**界面开发**两个阶段。

#### 1. 环境准备

首先安装核心依赖库：

```bash
pip install ultralytics PyQt5 opencv-python pandas
```

#### 2. 数据配置

创建一个名为 `road_litter.yaml` 的配置文件，定义数据集路径和类别：

```yaml
# road_litter.yaml
path: ./data/road_litter_dataset  # 数据集根目录
train: images/train                 # 训练集图片路径
val: images/val                     # 验证集图片路径
test: images/test                   # 测试集图片路径 (可选)
nc: 17                              # 类别数量
names: 
    0: Plastic Bottle
    1: Cans
    2: Paper Cup
    3: Cardboard
    4: Plastic Bag
    5: Plastic Wrapper
    6: Styrofoam
    7: Glass Bottle
    8: Tetra Pack
    9: Face Mask
    10: Paper Bag
    11: Plastic Cup
    12: Peel
    13: Rags
    14: Paperboard
    15: Pile of Leaves
    16: PaperBag
```

#### 3. 模型训练

使用 Ultralytics 提供的简洁 API 进行训练。由于图像尺寸已统一为 640x640，可以直接调用。

```python
from ultralytics import YOLO

# 1. 加载预训练的 YOLOv11 模型 (假设 Ultralytics 已支持 v11)
# 如果没有官方 v11，可以使用 YOLOv8n 作为替代基线
model = YOLO('yolov11n.pt')  

# 2. 开始训练
results = model.train(
    data='road_litter.yaml',      # 指定数据配置文件
    epochs=100,                   # 训练轮数
    imgsz=640,                    # 图像尺寸 (与数据集一致)
    batch=16,                     # 批处理大小
    name='road_litter_detect',    # 实验名称
    device=0                      # 使用 GPU (0 表示第一块显卡)
)
```

#### 4. GUI 界面与推理代码 (PyQt5 示例)

这是构建截图中类似界面的核心代码逻辑。它负责加载图片、调用模型检测、并在界面上显示结果。

```python
import sys
import cv2
import pandas as pd
from PyQt5.QtWidgets import QApplication, QMainWindow, QLabel, QPushButton, QVBoxLayout, QWidget, QFileDialog, QTableWidget, QTableWidgetItem, QComboBox, QSplitter
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import Qt
from ultralytics import YOLO

class LitterDetectionSystem(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("基于YOLOv11的路面垃圾细分类检测系统")
        self.setGeometry(100, 100, 1200, 800)

        # --- 加载模型 ---
        self.model = YOLO('runs/detect/road_litter_detect/weights/best.pt') # 加载训练好的权重
        self.class_names = self.model.names # 获取类别名称列表

        # --- GUI 布局 ---
        main_widget = QWidget(self)
        self.setCentralWidget(main_widget)
        layout = QVBoxLayout(main_widget)

        # 顶部标题
        title_label = QLabel("基于YOLOv11的路面垃圾细分类检测系统")
        title_label.setAlignment(Qt.AlignCenter)
        title_label.setStyleSheet("font-size: 24px; font-weight: bold;")
        layout.addWidget(title_label)

        # 分割窗口 (左侧图像，右侧控制)
        splitter = QSplitter(Qt.Horizontal)

        # --- 左侧：图像显示区域 ---
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setStyleSheet("border: 1px solid #ccc; background-color: #f0f0f0;")
        splitter.addWidget(self.image_label)

        # --- 右侧：控制面板 ---
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)

        # 文件导入按钮
        btn_import = QPushButton("导入图片")
        btn_import.clicked.connect(self.load_image)
        right_layout.addWidget(btn_import)

        # 检测结果区域
        result_label = QLabel("检测结果:")
        right_layout.addWidget(result_label)

        self.time_label = QLabel("用时: 0.0s")
        right_layout.addWidget(self.time_label)

        self.target_label = QLabel("目标数目: 0")
        right_layout.addWidget(self.target_label)

        # 目标筛选下拉框
        self.filter_combo = QComboBox()
        self.filter_combo.addItems(["全部"] + list(self.class_names.values()))
        self.filter_combo.currentIndexChanged.connect(self.update_table)
        right_layout.addWidget(self.filter_combo)

        # 表格显示详细信息
        self.table_widget = QTableWidget()
        self.table_widget.setColumnCount(6)
        self.table_widget.setHorizontalHeaderLabels(["序号", "类别", "置信度", "xmin", "ymin", "xmax", "ymax"])
        right_layout.addWidget(self.table_widget)

        # 操作按钮
        btn_save = QPushButton("保存结果")
        btn_save.clicked.connect(self.save_result)
        right_layout.addWidget(btn_save)

        splitter.addWidget(right_panel)
        layout.addWidget(splitter)

        # --- 数据存储 ---
        self.current_image = None
        self.detection_results = []

    def load_image(self):
        """加载图片并进行推理"""
        file_path, _ = QFileDialog.getOpenFileName(self, "选择图片", ".", "Images (*.png *.xpm *.jpg *.bmp *.gif)")
        if file_path:
            self.current_image = cv2.imread(file_path)
            self.current_image = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2RGB)
            
            # 进行推理
            results = self.model(self.current_image)
            
            # 解析结果
            self.detection_results = []
            for *xyxy, conf, cls in results[0].boxes:
                label = self.class_names[int(cls)]
                conf_val = round(float(conf) * 100, 2)
                xyxy_int = [int(x) for x in xyxy]
                self.detection_results.append([label, conf_val, *xyxy_int])
            
            # 更新界面
            self.update_display()
            self.update_table()

    def update_display(self):
        """在Label中显示图像和检测框"""
        if self.current_image is None:
            return
            
        # 复制图像用于绘制
        img_display = self.current_image.copy()
        
        # 在图像上绘制检测框
        for result in self.detection_results:
            label, conf, xmin, ymin, xmax, ymax = result
            cv2.rectangle(img_display, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)
            cv2.putText(img_display, f"{label} {conf}%", (xmin, ymin-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

        # 转换为QImage显示
        h, w, c = img_display.shape
        bytes_per_line = c * w
        q_img = QImage(img_display.data, w, h, bytes_per_line, QImage.Format_RGB888)
        self.image_label.setPixmap(QPixmap.fromImage(q_img).scaled(self.image_label.size(), Qt.KeepAspectRatio))

    def update_table(self):
        """更新下方表格数据"""
        filter_class = self.filter_combo.currentText()
        
        self.table_widget.setRowCount(0)
        for i, result in enumerate(self.detection_results):
            label, conf, xmin, ymin, xmax, ymax = result
            # 如果选择了特定类别且不匹配，则跳过
            if filter_class != "全部" and label != filter_class:
                continue
                
            row = self.table_widget.rowCount()
            self.table_widget.insertRow(row)
            self.table_widget.setItem(row, 0, QTableWidgetItem(str(i+1)))
            self.table_widget.setItem(row, 1, QTableWidgetItem(label))
            self.table_widget.setItem(row, 2, QTableWidgetItem(f"{conf}%"))
            self.table_widget.setItem(row, 3, QTableWidgetItem(str(xmin)))
            self.table_widget.setItem(row, 4, QTableWidgetItem(str(ymin)))
            self.table_widget.setItem(row, 5, QTableWidgetItem(str(xmax)))
            self.table_widget.setItem(row, 6, QTableWidgetItem(str(ymax)))

        # 更新统计信息
        self.target_label.setText(f"目标数目: {len(self.detection_results)}")

    def save_result(self):
        """保存检测结果"""
        if not self.detection_results:
            return
            
        # 这里可以实现保存为 CSV 或 JSON 的逻辑
        df = pd.DataFrame(self.detection_results, columns=["类别", "置信度", "xmin", "ymin", "xmax", "ymax"])
        df.to_csv("detection_result.csv", index=False, encoding='utf-8-sig')
        print("结果已保存为 detection_result.csv")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = LitterDetectionSystem()
    window.show()
    sys.exit(app.exec_())
```

#### 5. 运行系统

将上述代码保存为 `main.py`，确保你的数据集和训练好的模型路径正确，然后运行：

```bash
python main.py
```

这样就能得到一个具备图像导入、实时检测、结果表格展示和筛选功能的完整桌面应用。
