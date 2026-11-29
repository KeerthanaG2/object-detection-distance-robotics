CPU threads: 2 | GPU: Tesla T4

| Model | Device | Size (MB) | Latency (ms) | FPS | mAP50 |
|---|---|---|---|---|---|
| PyTorch FP32 | CPU | 6.51 | 156.9 | 6.4 | 0.714 |
| PyTorch FP32 | GPU | 6.51 | 8.8 | 114.2 | 0.714 |
| ONNX FP32 | CPU | 12.75 | 114.5 | 8.7 | 0.714 |
| ONNX INT8 | CPU | 6.21 | 111.0 | 9.0 | 0.715 |
