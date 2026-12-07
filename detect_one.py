"""Detect objects in a single image and print their bounding boxes."""
import argparse
from pathlib import Path

from projeto import PROJECT, trained_weights
from track_video import load_detector


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=PROJECT / "video_frames" / "frame_001.jpg")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()
    if not args.source.is_file():
        parser.error("Imagem não encontrada. Execute convert_video_images.py ou use --source imagem.jpg.")
    if not 0 < args.conf <= 1:
        parser.error("--conf deve estar entre 0 e 1.")
    model = load_detector(args.weights or trained_weights())
    result = model.predict(str(args.source), device="cpu", conf=args.conf, imgsz=320, verbose=False)[0]
    output = PROJECT / "runs" / "single_image" / f"{args.source.stem}_detected.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    result.save(filename=str(output))
    for box in result.boxes:
        name = result.names[int(box.cls.item())]
        coordinates = [round(value) for value in box.xyxy[0].tolist()]
        print(f"{name} | {box.conf.item():.2f} | {coordinates}")
    print(f"Imagem anotada: {output}")


if __name__ == "__main__":
    main()
