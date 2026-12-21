# 视网膜助手 · RetinaAssistant

糖尿病视网膜病变五级分类的教学原型。Python/PyTorch 负责训练、评估与 ONNX 导出，Windows C++17/Qt 6 桌面端使用 OpenCV 预处理图像，并通过 ONNX Runtime 在本地 CPU 推理。界面显示五类模型分数和复核提示，并支持导出文本报告。

**仅用于教学与实验，不用于筛查、临床诊断或治疗决策。** 模型分数并不等于临床风险概率，也未经过独立临床验证。

## 获取数据、训练和导出

1. 从 [APTOS 2019 数据页](https://www.kaggle.com/competitions/aptos2019-blindness-detection/data) 按其规则获取数据，把 `train.csv` 和 `train_images/` 放到 `data/raw/`。
2. 在 Windows 项目根目录运行：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train\train.py
.\.venv\Scripts\python.exe train\evaluate.py
.\.venv\Scripts\python.exe train\export_onnx.py
```

默认配置使用 EfficientNet-B0，输入为 `1 × 3 × 384 × 384`。训练或自行获取获准使用的模型后，将 `model.onnx` 和 `model.onnx.data` 同时放在 `models/`，不要只复制主模型文件。此仓库不分发权重、训练数据、眼底原图或生成的报告。

## 构建 Windows 桌面端

安装 Visual Studio 2022 的 C++ 工作负载、CMake、Qt 6 Widgets（MSVC x64）、OpenCV 和 ONNX Runtime C++（Windows x64）。把下面的三个示例路径替换为实际安装目录：

```powershell
cmake -S app -B app/build -G "Visual Studio 17 2022" -A x64 "-DCMAKE_PREFIX_PATH=C:/path/to/qt;C:/path/to/opencv/build" "-DONNXRUNTIME_ROOT=C:/path/to/onnxruntime"
cmake --build app/build --config Release
.\app\build\Release\RetinaAssistantApp.exe
```

如果启动时提示缺少 Qt 或 OpenCV 的 DLL，使用对应版本的 `windeployqt` 部署 Qt，并将 OpenCV 的 DLL 加入 PATH。导入合规的测试图像即可体验。详见[系统设计](docs/design.md)和[用户手册](docs/user_manual.md)。

`models/evaluation_results.json` 是项目内部验证的汇总指标，不代表临床表现。`kaggle/` 中保留训练脚本，运行时使用自己的 Kaggle 配置。
