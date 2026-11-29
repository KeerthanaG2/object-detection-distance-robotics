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

> Fill these in from `results/benchmark.md` after the Colab run.

**Detection (validation set):** mAP50 = `\_\_`, per class: cone `\_\_`, barrier `\_\_`, stop\_sign `\_\_`

**Edge optimization (before vs after):**

|Model|Device|Size (MB)|Latency (ms)|FPS|mAP50|
|-|-|-|-|-|-|
|PyTorch FP32|CPU|||||
|PyTorch FP32|GPU|||||
|ONNX FP32|CPU|||||
|ONNX INT8|CPU|||||

Annotated examples (FP32 vs INT8) are in `results/`.

### Optimization notes

* **INT8 static quantization** (ONNX Runtime): weights and activations become 8-bit using \~100 real images for calibration.
* **Detection head kept in FP32.** My first attempt quantized the whole network and the model detected nothing: the head outputs box coordinates (hundreds) and class scores (0 to 1) in one tensor, and an 8-bit range wide enough for the boxes rounds the scores to zero. Keeping only the small head in FP32 fixed it (tested: same detections as the FP32 model).
* ONNX needs opset 13 or higher for per-channel quantization.
* Not done: pruning (more effort, accuracy risk) and a lighter backbone (YOLOv8n is already the smallest YOLOv8).

## Limitations (honest notes)

* Distance is **approximate**. It assumes the real height of each class and a typical camera field of view. A different camera needs a different `hfov\_deg` or a calibrated `focal\_px`.
* **Barriers are the least accurate** because real barriers vary a lot in height.
* Objects cut off by the image edge or hidden behind something have a short box, so the distance comes out too large.
* The merged dataset is small and not from one camera, so it will not generalize to every scene.
* Camera tilt and uneven ground are ignored.

## Extra credit (theory only, not implemented)

**Stereo / epipolar geometry:** with two parallel cameras a baseline `B` apart, a point appears at `x\_left` and `x\_right`. The disparity is `d = x\_left - x\_right`, and depth is `Z = f \* B / d`. Nearby objects have large disparity. This needs two cameras, so it is not used here.

