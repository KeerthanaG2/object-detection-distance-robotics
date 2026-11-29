CPU threads: 2 | GPU: Tesla T4

| Model | Device | Size (MB) | Latency (ms) | FPS | mAP50 |
|---|---|---|---|---|---|
| PyTorch FP32 | CPU | 6.51 | 126.5 | 7.9 | 0.714 |
| PyTorch FP32 | GPU | 6.51 | 7.1 | 141.2 | 0.714 |
| ONNX FP32 | CPU | 12.75 | 122.8 | 8.1 | 0.714 |
| ONNX INT8 | CPU | 6.21 | 124.5 | 8.0 | 0.715 |
