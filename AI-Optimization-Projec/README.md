📂 प्रोजेक्ट स्ट्रक्चर (Final Deliverables)
AI-Optimization-Project/
│
├── README.md                # High-level summary
├── report.tex               # LaTeX source for PDF report
├── notes.md                 # Learning notes (Quantization, ONNX, TensorRT)
├── scripts/
│   ├── export_yolo_onnx.py  # YOLO → ONNX conversion
│   ├── export_ocr_onnx.py   # PaddleOCR → ONNX conversion
│   ├── build_trt.py         # ONNX → TensorRT conversion
│   └── benchmark.py         # Accuracy/Speed testing
├── results/
│   ├── accuracy_speed.csv   # Tabular results
│   └── charts.png           
└── references.md            # Sources & tutorials used

# AI Model Optimization: Quantization, ONNX, and TensorRT

## 📌 Objective
This project explores model optimization for deployment by:
- Applying **Quantization** (FP32, FP16, INT8)  
- Converting models to **ONNX** for interoperability  
- Optimizing inference with **TensorRT Engines**  

We tested this workflow on **YOLO (v8/v11)** and **PaddleOCR (PP-OCRv3/v5)** models.

---

## 🚀 Workflow
1. Train or use pre-trained models (YOLO, PaddleOCR).  
2. Export models to **ONNX** format.  
3. Build **TensorRT Engines** from ONNX (FP32, FP16, INT8).  
4. Benchmark accuracy and inference speed.  
5. Analyze **trade-offs** between speed and accuracy.  

---

## 🧪 Results (Example)
| Model         | Format   | Precision | FPS ↑ | Accuracy ↓ |
|---------------|----------|-----------|-------|------------|
| YOLOv8        | PyTorch  | FP32      | 120   | mAP = 51.2 |
| YOLOv8        | TensorRT | FP16      | 220   | mAP = 50.9 |
| YOLOv8        | TensorRT | INT8      | 350   | mAP = 50.1 |
| PaddleOCR v5  | PyTorch  | FP32      | 95    | F1 = 87.4  |
| PaddleOCR v5  | TensorRT | INT8      | 280   | F1 = 86.9  |

👉 Diagrams of pipeline and bar charts of FPS vs Accuracy can be attached here.  

---

## 🔧 Scripts
- `scripts/export_yolo_onnx.py` → Export YOLO to ONNX  
- `scripts/export_ocr_onnx.py` → Export PaddleOCR to ONNX  
- `scripts/build_trt.py` → Convert ONNX → TensorRT engine  
- `scripts/benchmark.py` → Compare accuracy & speed  

---

## 📂 Deliverables
- Clean conversion & benchmarking scripts  
- Converted models (`.onnx`, `.plan`)  
- Metrics in CSV + visual charts  
- Final report (PDF)  

---

## 📖 References
- [PyTorch Quantization Tutorial](https://pytorch.org/docs/stable/quantization.html)  
- [ONNX Documentation](https://onnx.ai/)  
- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/)  
- [Ultralytics YOLO Export Guide](https://docs.ultralytics.com/modes/export/)  
- [PaddleOCR Inference Guide](https://github.com/PaddlePaddle/PaddleOCR)  
