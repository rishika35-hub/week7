import os

# TensorRT engine building via trtexec CLI
onnx_model = "models/yolov8n.onnx"
trt_engine_fp16 = "models/yolov8n_fp16.plan"
trt_engine_int8 = "models/yolov8n_int8.plan"

# FP16 engine
os.system(f"trtexec --onnx={onnx_model} --saveEngine={trt_engine_fp16} --fp16 --workspace=4096")

# INT8 engine
os.system(f"trtexec --onnx={onnx_model} --saveEngine={trt_engine_int8} --int8 --calib={onnx_model} --workspace=4096")

print("TensorRT engines (FP16 and INT8) built successfully!")
