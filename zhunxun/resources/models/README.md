# 模型来源与校验

| 项 | 值 |
|---|---|
| 文件 | `yolov8n.onnx` |
| 大小 | 12,823,637 字节（约 12.2 MB） |
| SHA256 | `162EC5E9D2886FC411E4B81811C731E81A72C8F85571DE1E0AB040833D92D4F2` |
| 输入 | `images`: `float32[1, 3, 640, 640]`，RGB，0~1 |
| 输出 | `output0`: `float32[1, 84, 8400]`（4 框参数 + 80 类分数，无 objectness） |
| 来源 | Ultralytics YOLOv8n 的 ONNX 导出，经 Hugging Face 镜像获取：`salim4n/yolov8n-detect-onnx` 仓库中的 `yolov8n-onnx-web/yolov8n.onnx` |
| 许可 | Ultralytics YOLOv8 采用 AGPL-3.0；课程实践内部使用，答辩/交付时注明来源 |

## 为什么固定 640

YOLOv8n 的导出图里 DFL 头带有 `[1,4,16,8400]` 这类与输入尺寸绑定的常量，
不能简单把输入改成 416/512 后直接推理。要换输入尺寸，应使用
`ultralytics` 重新导出（`yolo export model=yolov8n.pt format=onnx imgsz=416`），
或走 int8 量化。当前 640 在 i7-13650HX 上单帧约 27~90 ms（受功耗策略影响），
配合自适应采样可达到 4x 左右实时。

## 重新获取

```powershell
curl.exe -L -o zhunxun\resources\models\yolov8n.onnx `
  "https://hf-mirror.com/salim4n/yolov8n-detect-onnx/resolve/main/yolov8n-onnx-web/yolov8n.onnx"
```
