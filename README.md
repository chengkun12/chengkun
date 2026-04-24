# 基于 YOLOv8 的垃圾识别分类系统（Python，C/S 架构）

这是一个典型的 **Client/Server** 架构示例：

- **Server 端（FastAPI）**：加载 YOLOv8 模型，接收图片并返回识别结果。
- **Client 端（Tkinter）**：桌面界面上传图片到服务端，展示 JSON 结果。

## 1. 环境准备

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> 需要你提前准备训练好的 YOLOv8 垃圾识别模型，并放在：`models/garbage_yolov8.pt`

也可通过环境变量指定模型：

```bash
export YOLO_MODEL_PATH=/your/path/best.pt
export CONF_THRESHOLD=0.25
```

## 2. 启动服务端

```bash
uvicorn server.app:app --host 0.0.0.0 --port 8000 --reload
```

健康检查：

```bash
curl http://127.0.0.1:8000/health
```

## 3. 启动客户端

```bash
python client/client.py
```

在客户端中：

1. 填写服务地址（默认：`http://127.0.0.1:8000/predict`）
2. 选择垃圾图片
3. 点击“开始识别”

## 4. 接口说明

### `POST /predict`

- 请求：`multipart/form-data`
- 字段：`file`（图片）

返回示例：

```json
{
  "count": 2,
  "top1": {
    "class_id": 1,
    "class_name": "recyclable",
    "confidence": 0.9321,
    "bbox_xyxy": [11.2, 33.6, 210.7, 415.9]
  },
  "detections": [
    {
      "class_id": 1,
      "class_name": "recyclable",
      "confidence": 0.9321,
      "bbox_xyxy": [11.2, 33.6, 210.7, 415.9]
    }
  ]
}
```

## 5. 可扩展方向

- 增加结果可视化（在客户端显示标注框）
- 支持批量图片识别
- 使用 Web 前端替代桌面客户端
- 引入鉴权和日志系统，用于生产部署
