import paddle
from paddleocr import PaddleOCR
import os

# Config
model_name = "ppocrv5"  # Replace with your trained model
onnx_model_path = "models/ppocrv5.onnx"

os.makedirs(os.path.dirname(onnx_model_path), exist_ok=True)

# Load PaddleOCR model
ocr = PaddleOCR(use_angle_cls=True, use_gpu=True, lang="en")

# Export to ONNX
ocr.model.export_onnx(
    save_dir=os.path.dirname(onnx_model_path),
    opset_version=12,
    simplify=True
)

print(f"PaddleOCR model exported to ONNX at {onnx_model_path}")
