# 系统设计

## 模块划分

本项目分为 Python 训练端和 C++/Qt GUI 端。

Python 训练端负责：

- 读取 APTOS 2019 眼底图像和标签；
- 训练 EfficientNet-B0 / ResNet18 五分类模型；
- 评估 accuracy、QWK、macro-F1、混淆矩阵；
- 导出 `models/model.onnx` 和 `models/model.onnx.data`。

C++/Qt GUI 端负责：

- 导入 jpg/png/bmp 眼底图像；
- 显示原图和显示用增强结果；
- 使用 ONNX Runtime 加载 `models/model.onnx`；
- 执行本地辅助分级推理；
- 显示 0-4 级概率和最高置信度类别；
- 生成 txt 分析报告。

## 数据流

1. 用户在 GUI 中导入眼底图像。
2. `MainWindow` 使用 Qt 读取文件字节，再由 OpenCV 解码为 `cv::Mat`。
3. `ImageProcessor` 将图像转换为 Qt 可显示的 `QImage`。
4. 用户点击“开始辅助识别”。
5. `DrClassifier` 检查 ONNX Runtime session 是否可用。
6. `ImageProcessor::preprocessForOnnx()` 执行训练一致的预处理：
   - 裁剪黑边；
   - BGR 转 RGB；
   - resize 到 384x384；
   - `[0, 1]` 归一化；
   - ImageNet mean/std 标准化；
   - 转为 NCHW float32。
7. ONNX Runtime 执行模型推理。
8. `DrClassifier` 对 logits 做 softmax，返回预测等级、类别名称、置信度和五类概率。
9. `MainWindow` 显示结果，`ReportGenerator` 写入分析报告。

## 模型文件约束

GUI 默认使用：

```text
models/model.onnx
models/model.onnx.data
models/labels.json
```

`model.onnx.data` 是 ONNX 外部权重文件，必须与 `model.onnx` 位于同一目录，否则 ONNX Runtime 无法完整加载模型。

## 安全与异常处理

- 没有导入图像时点击识别，会提示先导入图像。
- 缺少模型文件或外部权重文件时，GUI 显示模型未就绪，不崩溃。
- 图像读取失败时弹窗提示。
- 报告始终包含医学安全声明。

医学安全声明：本软件结果仅用于眼底图像分析与教学参考，不能替代医生诊断。
