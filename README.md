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

## 实现步骤：从数据到桌面 App

下面按运行顺序解释每一步。命令和安装方法见后面的「快速开始」。

### 1. 读取标签和眼底图像

[dataset.py](train/dataset.py) 把 `train.csv` 中的图像 ID 和 `diagnosis` 标签对应到 `train_images/` 里的文件。标签是 0–4 的整数。Dataset 每次取一张图：Pillow 解码，按亮度裁去黑边，再转为 RGB。最终交给 DataLoader 的是一张图的张量和一个整数标签，而不是文件名或病历文本。

### 2. 划分集合和构造训练批次

[train.py](train/train.py) 按类别分层划分，默认 **80% 训练、20% 验证**，随机种子为 `42`。两套图像变换都缩放到 `384 × 384` 并做 ImageNet 标准化；翻转、旋转等随机增强只用于训练，验证不加随机增强。训练集默认按类别频率设置加权采样，使少数类别有更多机会进入一个批次；验证集不做这类重采样。

### 3. 训练模型和保存检查点

[model.py](train/model.py) 从 torchvision 构造 EfficientNet-B0（默认）或 ResNet-18，将原分类头改成输出 5 个 logits。一个批次的流程是：图像前向计算 → 将 logits 与真值标签交给损失函数 → 反向传播 → 更新参数。默认用 Focal Loss，减弱已经容易分对的样本对损失的影响；它与上一步的加权采样分别作用在**损失**和**抽样**上。

每个训练周期后，用验证集计算指标。默认按 QWK 选出 `models/best_model.pth`，并保存最近一次的 `last_model.pth`；训练指标写进 `training_log.csv`。分辨率、学习率、批大小、轮数和早停等参数在 [config.yaml](train/config.yaml) 中设置。

### 4. 用验证集评估，不用单张图代替评估

[evaluate.py](train/evaluate.py) 读取指定检查点，按相同配置重建验证集，对每张图保存真实等级与预测等级，再汇总：

| 指标 | 看什么 |
| --- | --- |
| Accuracy | 预测等级与实际标签完全相同的比例 |
| QWK | 考虑等级顺序；差 3 级比差 1 级受到更大的惩罚 |
| Macro-F1 | 先计算每一类 F1，再对类别平均 |
| 混淆矩阵 | 哪些真实等级经常被误分成哪一类 |

这里验证的是内部划分上的表现，不是外部测试，更不是临床验证。

### 5. 把 PyTorch 检查点变成桌面端可用的 ONNX

[export_onnx.py](train/export_onnx.py) 按配置重建网络并加载权重，在 CPU 上用 `1 × 3 × 384 × 384` 的示例张量导出计算图，输入名为 `input`，输出名为 `output`。导出后脚本用 Python ONNX Runtime 和随机张量试跑，确认这条加载与执行链路可用；它没有用真实图像比对 Python 与 C++ 的结果一致性。桌面端使用的是 ONNX 和同目录的外部权重，不会直接读取 `.pth`。

### 6. 桌面 App 把一张图变成模型输入

[MainWindow.cpp](app/MainWindow.cpp) 通过 Qt 选文件、读字节，再交给 OpenCV 解码。之后 [ImageProcessor.cpp](app/ImageProcessor.cpp) 分两路处理：

- **展示：** 生成适合界面显示的图像，可开启 CLAHE 局部对比度增强。它只改变预览。
- **推理：** 由原始解码图裁黑边并缩放到 `384 × 384`；BGR 转 RGB，像素除以 255，逐通道减均值、除以标准差，再把交错像素排成模型需要的 NCHW 张量。训练端和桌面端用不同图像库，项目没有宣称两边的预处理结果逐像素完全相同。

### 7. 本地推理、展示分数并导出 TXT

[DrClassifier.cpp](app/DrClassifier.cpp) 加载 ONNX Runtime 会话，检查模型和外部权重，送入一张图的张量，在本机 CPU 获取 logits。它用 softmax 转成五个相对分数，再取最高分对应的等级。界面根据等级和分数展示提示，不把分数当成经过校准的临床风险。成功识别后，[ReportGenerator.cpp](app/ReportGenerator.cpp) 把当前图像信息、模型信息、预测分数和免责声明写入 TXT。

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

## App 使用说明书

1. **启动并检查模型。** 运行 `RetinaAssistantApp.exe`。右侧显示「模型状态：已加载」才可以识别。若未加载，打开「设置」选择 `model.onnx`，确认 `model.onnx.data` 与它同目录，并应用设置。
2. **导入图像。** 点击「导入眼底图像」（`Ctrl+O`），选取有权使用的 JPG、JPEG、PNG 或 BMP。先确认中间预览和文件名正确。
3. **可选：看增强预览。** 点「图像预处理」（`Ctrl+P`）对比原图与处理后的显示图；不点也可以直接识别。CLAHE 不会改动模型输入。
4. **开始识别。** 点「开始辅助识别」（`Ctrl+R`），到右侧查看预测等级、五类分数和复核提示。分数接近或置信度较低时，不要把最高分当作可靠诊断。
5. **保存或开始下一张。** 识别成功后点「生成分析报告」（`Ctrl+S`）。默认保存到 `output/reports/`，弹窗会给出准确路径。点「清空结果」（`Ctrl+L`）后可处理下一张。不要公开带真实受检者信息的图像或报告。

设置项、快捷键与故障排查见 [完整 App 使用说明书](docs/user_manual.md)。
