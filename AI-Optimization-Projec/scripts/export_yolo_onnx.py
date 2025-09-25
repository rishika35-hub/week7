import torch
from ultralytics import YOLO

# Load model
model = YOLO("yolov8n.pt")  # Replace with your trained model

# Export to ONNX
model.export(format="onnx", opset=12, dynamic=False, simplify=True, imgsz=640)

print("YOLO model exported to ONNX successfully!")
