# Object Detection + Distance Estimation for Robotics Navigation

**Author:** Keerthana Sai Gazula
**GitHub:** [KeerthanaG2](https://github.com/KeerthanaG2)

Technical assignment for the Machine Learning role at ERIC Robotics.

The pipeline detects **cones, barriers and stop signs** in a camera image, estimates how far each one is from the robot (single camera, pure geometry), draws labels like `Cone, 1.5m`, and shows how to make the model run faster on limited hardware (ONNX + INT8).

## Contact

|||
|-|-|
|Name|Keerthana Sai Gazula|
|Phone|+91 6369314949|
|Email|keerthanasaig21@gmail.com|

\---

## How it works

```
image / video frame
      |
      v
 YOLOv8n detector (fine-tuned)  -->  boxes + class (cone / barrier / stop\_sign)
      |
      v
 Pinhole distance estimator     -->  distance in metres per box
      |
      v
 Annotated frame:  "Cone, 1.5m"
```

|Part|What I used|Why|
|-|-|-|
|Detector|YOLOv8n (COCO-pretrained), fine-tuned|Small, fast, one-line transfer learning, exports easily to ONNX|
|Data|Two public Roboflow datasets merged into one 3-class set|BDD100K has no cone or barrier class, and "stop sign" is hidden inside a generic "traffic sign" class|
|Distance|Pinhole camera model|Needs only the box + a known object height. No second camera or extra model|
|Edge|ONNX export + INT8 quantization|Smaller file, faster on CPU, runs on many devices|

### Why not BDD100K

BDD100K's 10 detection classes are car, truck, bus, person, rider, bike, motor, train, traffic light, traffic sign. There are no cones or barriers, so it cannot train the three target classes. The assignment allows other datasets, so `src/data/prepare\_dataset.py` downloads a road-work dataset (cone, barrier) and a traffic-sign dataset (stop) and re-labels them into `cone=0, barrier=1, stop\_sign=2`.

### Distance estimation (geometry)

Similar triangles through the camera lens:

```
bbox\_height\_px / focal\_px = real\_height\_m / distance\_m
=>  distance\_m = real\_height\_m \* focal\_px / bbox\_height\_px
```

* `real\_height\_m` per class is in `configs/config.yaml` (cone 0.70 m, barrier 1.00 m, stop sign 0.75 m).
* `focal\_px = (image\_width / 2) / tan(HFOV / 2)`. The default horizontal field of view is 70 degrees (typical dashcam). For a real camera, measure it once with `calibrate\_focal()` in `src/distance/estimator.py`: put a cone at a known distance and read its box height.

## Project structure

```
configs/config.yaml            all settings (classes, dataset sources, heights, camera)
src/data/prepare\_dataset.py    download + merge datasets into 3 classes
src/detection/train.py         fine-tune YOLOv8n
src/detection/detector.py      inference wrapper (.pt or .onnx)
src/distance/estimator.py      pinhole distance maths
src/utils/visualization.py     draws "Cone, 1.5m" labels
src/pipeline.py                detect -> distance -> annotate (images, folders, video)
src/optimization/export\_quantize.py   ONNX export + INT8 quantization
src/optimization/benchmark.py  FPS / size / mAP on CPU and GPU
tests/test\_distance.py         unit tests for the geometry
notebooks/colab\_train.ipynb    runs everything on a free Colab GPU
```

## Run it

```bash
pip install -r requirements.txt

# 1. build the dataset (needs a free Roboflow API key)
python -m src.data.prepare\_dataset --api-key YOUR\_KEY

# 2. fine-tune (GPU recommended; the Colab notebook does this)
python -m src.detection.train

# 3. detect + estimate distance
python -m src.pipeline --source path/to/images\_or\_video --weights models/best.pt

# 4. optimize and benchmark
python -m src.optimization.export\_quantize --weights models/best.pt --calib data/merged/train/images
python -m src.optimization.benchmark --pt models/best.pt --onnx models/best.onnx \\
    --int8 models/best\_int8.onnx --data data/merged/data.yaml --image path/to/test.jpg

# unit tests
pytest
```

## Results

All numbers are on the **held-out test split**, measured on Google Colab (2 shared CPU threads, Tesla T4 GPU), 640x640 input.

**Detection (YOLOv8n, FP32):** mAP50 = **0.684** (validation 0.713). Per class: cone 0.74, barrier 0.31, stop_sign 1.00.

**Edge optimization (before vs after):**

| Model | Device | Size (MB) | Latency, median (ms) | FPS | mAP50 |
|---|---|---|---|---|---|
| PyTorch FP32 (before) | CPU | 6.51 | 114.5 | 8.7 | 0.684 |
| PyTorch FP32 (before) | GPU | 6.51 | 9.3 | 107.7 | 0.684 |
| ONNX FP32 | CPU | 12.75 | 101.8 | 9.8 | 0.691 |
| ONNX INT8 (after) | CPU | 6.21 | 100.6 | 9.9 | 0.682 |

Full table with spread (p25-p75) and per-class scores: [`results/benchmark.md`](results/benchmark.md).

What this shows, honestly:
- **GPU is about 12x faster than CPU** (107 vs 9 FPS).
- **INT8 shrinks the model by about 51% vs ONNX FP32** (12.75 to 6.21 MB) and costs only about 0.9 points of mAP50.
- **INT8 did not make the model faster on this CPU.** The three CPU rows (100-115 ms) overlap within the noise of a shared Colab machine, so I do not claim a speedup. A real gain would need CPU instructions built for INT8 (for example VNNI or ARM dot-product) or a runtime like OpenVINO / TensorRT. Smaller size and memory are the proven benefit here.

Before vs after on the same image (left FP32, right INT8, near-identical detections):

![FP32 vs INT8](results/before_after_int8.jpg)

Examples for all three classes with distances:

![Examples](results/examples_all_classes.jpg)

### Optimization notes
- **INT8 static quantization** (ONNX Runtime, per-channel): weights and activations become 8-bit using about 100 real images for calibration.
- **Detection head kept in FP32.** My first attempt quantized the whole network and the model detected nothing: the head outputs box coordinates (hundreds) and class scores (0 to 1) in one tensor, and an 8-bit range wide enough for the boxes rounds the scores to zero. Keeping only the small head in FP32 fixed it.
- ONNX needs opset 13 or higher for per-channel quantization.
- Benchmark is fair by design: models are timed in turns, median of 100 runs, and differences under about 15% are treated as noise.
- Not done: pruning (more effort, accuracy risk) and a lighter backbone (YOLOv8n is already the smallest YOLOv8).

## Limitations (honest notes)

- Distance is **approximate**. It assumes the real height of each class and a known camera field of view. A different camera needs a different `hfov_deg` or a calibrated `focal_px`.
- **Barriers are the least accurate** (mAP50 about 0.31) because real barriers vary a lot in shape and height. This is the main weakness.
- **The stop-sign score (1.00) rests on only 9 test boxes**, so read it as "works on clean examples", not as a reliable number.
- Distance values are only meaningful when the camera field of view is known. The example images are random dataset photos with unknown cameras, so their distances are illustrative, not measured.
- Objects cut off by the image edge or partly hidden have a short box, so the distance comes out too large.
- The merged dataset is small and not from one camera, so it will not generalize to every scene.
- A third source class (tubular markers) was dropped to keep exactly the three required classes.
- Camera tilt and uneven ground are ignored.

## Extra credit (theory only, not implemented)

**Stereo / epipolar geometry:** with two parallel cameras a baseline `B` apart, a point appears at `x\_left` and `x\_right`. The disparity is `d = x\_left - x\_right`, and depth is `Z = f \* B / d`. Nearby objects have large disparity. This needs two cameras, so it is not used here.

