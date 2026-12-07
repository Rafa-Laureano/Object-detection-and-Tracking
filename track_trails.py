from collections import defaultdict, deque

import cv2
import numpy as np
from ultralytics.utils.files import increment_path

from track_video import tracking_options, load_detector, target_class_ids
from projeto import PROJECT

TRAIL_LENGTH = 40

# OpenCV colors are in BGR order.
TRAIL_COLORS = [
    (80, 255, 80),
    (0, 220, 255),
    (255, 180, 60),
    (210, 100, 255),
    (255, 220, 80),
]


def main():
    args = tracking_options("Desenha as trajetórias recentes de cada ID do ByteTrack.")
    capture = cv2.VideoCapture(str(args.source))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not np.isfinite(fps) or fps <= 0:
            raise RuntimeError(f"Could not read the video frame rate: {args.source}")
    finally:
        capture.release()

    model = load_detector(args.weights)

    results = model.track(
        source=str(args.source),
        tracker="bytetrack.yaml",
        device="cpu",
        conf=args.conf,
        classes=target_class_ids(model, args.target),
        stream=True,
        save=False,
        verbose=False,
    )

    trails = defaultdict(lambda: deque(maxlen=TRAIL_LENGTH))
    # Cada execução ocupa uma nova pasta, assim como model.track(save=True).
    directory = increment_path(PROJECT / "runs" / "trails" / f"{args.source.stem}_conf_{args.conf:.2f}", mkdir=True)
    output = directory / f"{args.source.stem}_with_all_trails.mp4"
    writer = None
    frames_written = 0

    try:
        for result in results:
            frame = result.plot()
            boxes = result.boxes

            if boxes is not None and boxes.id is not None:
                track_ids = boxes.id.int().cpu().tolist()
                centers = boxes.xywh[:, :2].cpu().tolist()

                for track_id, (center_x, center_y) in zip(track_ids, centers):
                    trail = trails[track_id]
                    trail.append((round(center_x), round(center_y)))

                    if len(trail) >= 2:
                        points = np.asarray(trail, dtype=np.int32).reshape(-1, 1, 2)
                        color = TRAIL_COLORS[track_id % len(TRAIL_COLORS)]
                        cv2.polylines(
                            frame, [points], False, color, 3, cv2.LINE_AA
                        )

            height, width = frame.shape[:2]
            if args.traffic:
                x = round(width * args.line)
                start, end = (x, 0), (x, height - 1)
            else:
                y = round(height * args.line)
                start, end = (0, y), (width - 1, y)
            cv2.line(frame, start, end, (0, 210, 255), 1, cv2.LINE_AA)

            if writer is None:
                writer = cv2.VideoWriter(
                    str(output),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    fps,
                    (width, height),
                )
                if not writer.isOpened():
                    raise RuntimeError(f"Could not create output video: {output}")

            writer.write(frame)
            frames_written += 1

    finally:
        if writer is not None:
            writer.release()

    if frames_written == 0:
        raise RuntimeError("No video frames were processed.")

    print(f"Frames saved: {frames_written}")
    print(f"Track IDs seen: {len(trails)}")
    print(f"Saved video: {output}")


if __name__ == "__main__":
    main()
