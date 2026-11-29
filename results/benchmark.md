CPU threads: 2 | GPU: Tesla T4
Latency = median of 100 runs per model, models timed in turns. Differences under ~15% between rows are within noise on a shared machine.
Accuracy (mAP50) measured on the 'test' split

| Model | Device | Size (MB) | Latency, median (ms) | p25-p75 (ms) | FPS | mAP50 | Per class mAP50 |
|---|---|---|---|---|---|---|---|
| PyTorch FP32 | CPU | 6.51 | 114.5 | 112-126 | 8.7 | 0.684 | cone 0.74 / barrier 0.31 / stop_sign 1.00 |
| PyTorch FP32 | GPU | 6.51 | 9.3 | 9-10 | 107.7 | 0.684 | cone 0.74 / barrier 0.31 / stop_sign 1.00 |
| ONNX FP32 | CPU | 12.75 | 101.8 | 100-116 | 9.8 | 0.691 | cone 0.74 / barrier 0.33 / stop_sign 1.00 |
| ONNX INT8 | CPU | 6.21 | 100.6 | 98-113 | 9.9 | 0.682 | cone 0.73 / barrier 0.32 / stop_sign 0.99 |
