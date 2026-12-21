# 视网膜助手 · RetinaAssistant

RetinaAssistant 是一个用于学习**糖尿病视网膜病变（DR）五级图像分类**的桌面教学项目。它包含两部分：用 Python 训练并评估模型，再把模型导出为 ONNX，让 Windows 桌面程序在本机 CPU 上推理。桌面端支持导入眼底图像、对比原图与增强预览、查看五类模型分数和复核提示，以及导出 TXT 报告。

> **仅供教学和实验。** 不用于医疗筛查、临床诊断或治疗决策。模型分数不是患者的临床风险概率，项目也没有经过独立临床验证。

## 技术栈

| 环节 | 技术 | 在这个项目中负责什么 |
| --- | --- | --- |
| 数据与预处理 | pandas、Pillow、NumPy、torchvision | 读取 APTOS 2019 标签和图像、裁剪黑边、调整尺寸、归一化；训练时另做数据增强 |
| 模型训练 | Python 3.12（下文示例）、PyTorch、torchvision | 默认使用 EfficientNet-B0，支持 ResNet-18；将分类头改成 5 类。CUDA 可用时使用 GPU 训练，否则用 CPU |
| 训练策略 | YAML、PyTorch DataLoader | 默认配置包含 Focal Loss、加权采样、余弦学习率调度和早停；按验证集 QWK 选择最佳权重 |
| 模型评估 | scikit-learn、Matplotlib | 统计 Accuracy、QWK、Macro-F1，输出逐类指标和混淆矩阵 |
| 模型导出 | ONNX、ONNX Script、Python ONNX Runtime | 将 PyTorch 检查点导出为 ONNX（opset 18）；用随机输入试跑 CPU 推理，检查模型可加载且能输出 |
| Windows 桌面端 | C++17、Qt 6 Widgets、OpenCV、ONNX Runtime C++ API | Qt 做图像选择、预览和界面；OpenCV 做解码和预处理；ONNX Runtime 在本机 CPU 执行模型；桌面端不需要安装 Python |
| 构建 | CMake、Visual Studio 2022 / MSVC x64 | 编译并链接 Qt、OpenCV 和 ONNX Runtime；构建后复制 ONNX Runtime DLL 到程序目录 |

## 数据如何走通

```text
APTOS 2019 原图 + 标签
    -> PyTorch 训练与验证 -> best_model.pth -> ONNX 导出
Windows 桌面端导入图片
    -> OpenCV 解码和预处理 -> ONNX Runtime 本地推理
    -> 五类分数、预测等级和复核提示 -> 可选 TXT 报告
```

- **输入协议：** 桌面端每次推理一张图。裁掉黑边并缩放到 384 × 384，转为 RGB，把像素缩放到 `[0, 1]`，用 ImageNet 的均值和标准差标准化，最后打包成 `float32`、NCHW 的 `1 × 3 × 384 × 384` 张量。CLAHE 用于增强**显示预览**，不是模型输入的一部分。
- **输出协议：** 模型输出 5 个 logits，桌面端做 softmax 后显示各类分数。级别编号 0–4 对应 No DR、Mild、Moderate、Severe、Proliferative DR，映射见 [labels.json](models/labels.json)。
- **验证边界：** 导出脚本的随机输入测试不等于验证 Python 和 C++ 输出逐项一致，也不代表临床有效性。仓库的 [评估汇总](models/evaluation_results.json) 是一次内部验证记录；界面帮助和导出报告里的评估数字是固定示例，不会随新模型自动更新。

## 快速开始

### 1. 获取数据、训练并导出模型

按 [APTOS 2019 数据规则](https://www.kaggle.com/competitions/aptos2019-blindness-detection/data) 获取数据。把 `train.csv` 和 `train_images/` 放到仓库的 `data/raw/` 目录。然后在仓库根目录用 PowerShell 执行：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train\train.py
.\.venv\Scripts\python.exe train\evaluate.py
.\.venv\Scripts\python.exe train\export_onnx.py
```

默认读取 [train/config.yaml](train/config.yaml)。默认最佳检查点是 `models/best_model.pth`；评估和导出也可以用 `--checkpoint` 选择其他检查点。默认开启预训练初始化，首次可能需要下载 torchvision 的预训练权重；不使用预训练时可把配置中的 `use_pretrained` 改为 `false`。不要加载来源不明的 PyTorch 检查点。

桌面端当前会检查外部权重文件。请把同一次导出的 `model.onnx` 和 `model.onnx.data` 成对放在 `models/`，并保留 `labels.json`；不要只拷贝 ONNX 主文件。如果导出工具只产生单文件 ONNX，需先确认导出格式与桌面端的外部权重检查兼容。

### 2. 构建并运行 Windows 桌面端

准备 **Visual Studio 2022**（安装“使用 C++ 的桌面开发”工作负载）、**CMake 3.16+**、**Qt 6 Widgets（MSVC x64）**、**OpenCV（Windows x64）** 和 **ONNX Runtime C++（Windows x64）**。以下路径是示例，换成你实际安装的目录：

```powershell
cmake -S app -B app/build -G "Visual Studio 17 2022" -A x64 `
  "-DCMAKE_PREFIX_PATH=C:/path/to/qt;C:/path/to/opencv/build" `
  "-DONNXRUNTIME_ROOT=C:/path/to/onnxruntime"
cmake --build app/build --config Release
.\app\build\Release\RetinaAssistantApp.exe
```

- CMake 找不到 OpenCV 时，检查 `OpenCVConfig.cmake` 的位置，必要时用 `-DOpenCV_DIR=...` 指向该目录。
- 启动时缺少 Qt DLL 或平台插件，使用同一 Qt 版本的 `windeployqt`；缺少 OpenCV DLL，把对应版本的 DLL 目录加入 PATH。
- 若程序显示模型未就绪，先检查 `models/` 里的 ONNX 主文件和外部权重是否齐全，再导入有权使用的本地测试图像。操作见 [用户手册](docs/user_manual.md)。

## 从哪里读源码

| 路径 | 内容 |
| --- | --- |
| [`train/`](train/) | 数据读取、模型定义、训练、评估、ONNX 导出和单图预测 |
| [`app/MainWindow.cpp`](app/MainWindow.cpp) | 文件导入、预览、触发识别、展示结果与报告入口 |
| [`app/ImageProcessor.cpp`](app/ImageProcessor.cpp) | 显示增强和推理预处理，两条路径分开 |
| [`app/DrClassifier.cpp`](app/DrClassifier.cpp) | ONNX 模型加载、张量推理、softmax 与类别映射 |
| [`app/ReportGenerator.cpp`](app/ReportGenerator.cpp) | 生成 TXT 报告 |
| [`kaggle/`](kaggle/) | Kaggle 训练脚本；使用自己的环境和配置 |
| [`docs/`](docs/) | [系统设计](docs/design.md)、[项目概览](docs/project_overview.md)与[用户手册](docs/user_manual.md) |

## 数据与许可

项目源码和随附技术文档按 [MIT 许可证](LICENSE) 发布。仓库不分发训练数据、眼底原图、模型权重、生成的报告或本地依赖。APTOS 2019 数据和第三方库各自遵循原有条款，不因本仓库采用 MIT 而改变。
