# Notes on Quantization, ONNX, and TensorRT

## Quantization
- **PTQ (Post Training Quantization):** Applied after training. Faster, but may drop accuracy.
- **QAT (Quantization Aware Training):** Trains with simulated quantization. More accurate.
- **Precisions:**
  - FP32 → Baseline (high accuracy, slow)
  - FP16 → Faster, smaller size
  - INT8 → 2-4x faster, minor accuracy drop

Benefits:
- Reduced model size
- Faster inference on edge devices

Drawbacks:
- Accuracy may degrade
- Requires calibration (for INT8)

---

## ONNX
- Open Neural Network Exchange (ONNX) is an open standard.
- Allows models to move across frameworks.
- ONNX Runtime ensures portability.
- Supports versioning and wide operator sets.

---

## TensorRT
- NVIDIA’s inference optimizer for GPUs.
- Features:
  - Layer fusion
  - Kernel auto-tuning
  - Precision modes (FP32, FP16, INT8)
- Integrates with ONNX models.
- Gives 2-4x speed improvements.
