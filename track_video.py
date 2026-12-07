import argparse
from pathlib import Path

from ultralytics import YOLO

from checkpoint_compat import adapt_legacy_attention
from projeto import PROJECT, VIDEO, COURSE, trained_weights

CONF_CORREDOR = 0.50
CONF_TRAFEGO = 0.10


def tracking_options(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--traffic", action="store_true", help="Reproduzir o Day 3 com carros.")
    parser.add_argument("--source", type=Path, help="Vídeo de entrada.")
    parser.add_argument("--weights", type=Path, help="Checkpoint YOLO.")
    parser.add_argument("--conf", type=float, help="Confiança mínima do detector.")
    parser.add_argument("--line", type=float, help="Posição relativa da linha entre 0 e 1.")
    args = parser.parse_args()
    if args.conf is None:
        args.conf = CONF_TRAFEGO if args.traffic else CONF_CORREDOR
    if args.source is None:
        args.source = COURSE / "traffic_video.mp4" if args.traffic else VIDEO
    if args.weights is None:
        args.weights = COURSE / "best.pt" if args.traffic else trained_weights()
    if args.line is None:
        args.line = 0.50 if args.traffic else 0.68
    if not (0 < args.line < 1 and 0 < args.conf < 1):
        parser.error("--line e --conf devem ficar entre 0 e 1.")
    for path in (args.weights, args.source):
        if not path.is_file():
            raise FileNotFoundError(path)
    return args


def load_detector(weights):
    model = YOLO(str(weights))
    adapt_legacy_attention(model.model)
    print(f"Checkpoint: {weights}\nClasses: {model.names}", flush=True)
    return model


def main():
    args = tracking_options("Rastreia com ByteTrack e conta cruzamentos uma vez por ID.")
    model = load_detector(args.weights)
    target = "car" if args.traffic else "person"
    if target not in model.names.values():
        raise ValueError(f"O checkpoint precisa conter a classe '{target}' para esta contagem.")
    results = model.track(
        source=str(args.source),
        tracker="bytetrack.yaml",
        device="cpu",
        conf=args.conf,
        stream=True,
        save=True,
        project=str(PROJECT / "runs" / "tracking"),
        name=f"{args.source.stem}_conf_{args.conf:.2f}",
        verbose=False,
    )

    previous_side = {}
    counted_ids = set()
    frame_number = 0
    for frame_number, result in enumerate(results, start=1):
        boxes = result.boxes
        if boxes is None or boxes.id is None:
            continue
        height, width = result.orig_shape
        line = width * args.line if args.traffic else height * args.line
        centers = boxes.xywh[:, 0 if args.traffic else 1].cpu().tolist()
        ids = boxes.id.int().cpu().tolist()
        classes = boxes.cls.int().cpu().tolist()

        for track_id, class_id, center in zip(ids, classes, centers):
            if result.names[class_id] != target or center == line:
                continue
            # A origem dos pixels fica no canto superior esquerdo.
            after_line = center < line if args.traffic else center > line
            if previous_side.get(track_id) is False and after_line and track_id not in counted_ids:
                counted_ids.add(track_id)
                print(f"Cruzamento no quadro {frame_number}, {target} ID {track_id}")
            previous_side[track_id] = after_line

    if frame_number == 0:
        raise RuntimeError("Nenhum frame processado.")
    direction = "direita → esquerda" if args.traffic else "cima → baixo"
    print(f"{frame_number} quadros. Cruzamentos {target} ({direction}): {len(counted_ids)}")
    print(f"Vídeo com IDs: {model.predictor.save_dir}")


if __name__ == "__main__":
    main()
