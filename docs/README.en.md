# Object Detection and Tracking — Quick Start

[Full tutorial in Portuguese](../README.md)

Learn object detection, multi-object tracking, line-crossing counts and trajectories with Python, YOLO12n, OpenCV and ByteTrack. The included example video contains a corridor scene; the default tracking class is `person`. A GPU is not required.

## Install

Use Python 3.12. On Ubuntu, from a terminal:

```bash
git clone https://github.com/Rafa-Laureano/Object-detection-and-Tracking.git
cd Object-detection-and-Tracking
bash preparar_ubuntu.sh
source .venv/bin/activate
```

If Python 3.12 is not available, see the [installation section](../README.md#2-instalação) for uv and manual Windows instructions.

## Run without training

```bash
python detect_video.py
python track_video.py
python track_trails.py
```

The included pretrained checkpoint is used on a fresh clone. Open the outputs under `runs/video_detections*/`, `runs/tracking/` and `runs/trails/`. The tracking console reports top-to-bottom line crossings, counting each track ID at most once. For a live webcam demo, run `python detect_webcam.py`; press Q or Esc to exit.

## Train a custom detector

```bash
python convert_video_images.py
python label_img.py
# Complete the manual annotations in YOLO format before continuing.
python prepare_dataset.py
python train_and_detect.py
python detect_video.py
python track_video.py
python track_trails.py
```

Label every frame, save matching TXT files (empty only for reviewed negative images), then prepare the dataset. Training uses five epochs on CPU by default and selects `best.pt`. The default training run activates the new checkpoint; use `--weights models/yolo12n.pt` to return to the pretrained model.

For your own traffic video:

```bash
python track_video.py --traffic --source "traffic.mp4"
python track_trails.py --traffic --source "traffic.mp4"
```

The traffic example uses class `car` and a vertical line, counting right-to-left crossings. Supply your own video. Adjust `--conf`, `--line` and `--target` as needed; use `--help` to see script options.

See the [complete tutorial](../README.md) for annotation, dataset structure, configuration, dependencies and troubleshooting.

Author: [Rafaella Laureano Dias](https://github.com/Rafa-Laureano).
