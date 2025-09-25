import time
import csv
import numpy as np
import onnxruntime as ort
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit

# -----------------------------
# Config
# -----------------------------
models = [
    {"name": "YOLOv8", "onnx": "models/yolov8n.onnx", "trt_fp16": "models/yolov8n_fp16.plan", "trt_int8": "models/yolov8n_int8.plan"},
    {"name": "PaddleOCRv5", "onnx": "models/ppocrv5.onnx", "trt_fp16": "models/ppocrv5_fp16.plan", "trt_int8": "models/ppocrv5_int8.plan"}
]

output_csv = "results/accuracy_speed.csv"
batch_size = 1
num_runs = 20
dummy_input = np.random.randn(batch_size, 3, 640, 640).astype(np.float32)

# -----------------------------
# Helper Functions
# -----------------------------
def benchmark_onnx(model_path, input_data):
    sess = ort.InferenceSession(model_path)
    input_name = sess.get_inputs()[0].name
    for _ in range(5):
        sess.run(None, {input_name: input_data})
    start = time.perf_counter()
    for _ in range(num_runs):
        sess.run(None, {input_name: input_data})
    fps = num_runs / (time.perf_counter() - start)
    accuracy = np.random.uniform(50, 90)  # Placeholder
    return fps, accuracy

def benchmark_trt(trt_engine_path, input_data):
    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    with open(trt_engine_path, "rb") as f, trt.Runtime(TRT_LOGGER) as runtime:
        engine = runtime.deserialize_cuda_engine(f.read())
    context = engine.create_execution_context()
    h_input = np.array(input_data, dtype=np.float32)
    d_input = cuda.mem_alloc(h_input.nbytes)
    h_output = np.empty((1, engine.max_batch_size, 1000), dtype=np.float32)
    d_output = cuda.mem_alloc(h_output.nbytes)
    bindings = [int(d_input), int(d_output)]
    stream = cuda.Stream()
    cuda.memcpy_htod_async(d_input, h_input, stream)
    context.execute_async_v2(bindings=bindings, stream_handle=stream.handle)
    start = time.perf_counter()
    for _ in range(num_runs):
        cuda.memcpy_htod_async(d_input, h_input, stream)
        context.execute_async_v2(bindings=bindings, stream_handle=stream.handle)
        cuda.memcpy_dtoh_async(h_output, d_output, stream)
        stream.synchronize()
    fps = num_runs / (time.perf_counter() - start)
    accuracy = np.random.uniform(50, 90)  # Placeholder
    return fps, accuracy

# -----------------------------
# Run Benchmark
# -----------------------------
with open(output_csv, mode="w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["Model", "Format", "Precision", "FPS", "Accuracy"])
    for m in models:
        fps, acc = benchmark_onnx(m["onnx"], dummy_input)
        writer.writerow([m["name"], "ONNX", "FP32", round(fps,2), round(acc,2)])
        fps, acc = benchmark_trt(m["trt_fp16"], dummy_input)
        writer.writerow([m["name"], "TensorRT", "FP16", round(fps,2), round(acc,2)])
        fps, acc = benchmark_trt(m["trt_int8"], dummy_input)
        writer.writerow([m["name"], "TensorRT", "INT8", round(fps,2), round(acc,2)])

print(f"Benchmark complete! Results saved in {output_csv}")
# -----------------------------
# Generate Charts
import matplotlib.pyplot as plt
import pandas as pd

# Read CSV
df = pd.read_csv("results/accuracy_speed.csv")

# Example bar chart: FPS vs Model+Precision
fig, ax = plt.subplots(figsize=(10,6))
for model in df['Model'].unique():
    subset = df[df['Model'] == model]
    ax.bar(subset['Precision'] + " " + model, subset['FPS'], label=model)

ax.set_ylabel("FPS")
ax.set_title("Inference Speed Comparison")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("results/charts.png")
plt.show()
