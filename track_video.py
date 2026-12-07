import argparse
from pathlib import Path

from ultralytics import YOLO

from checkpoint_compat import adapt_legacy_attention
from projeto import PROJECT, VIDEO, trained_weights, BASE_WEIGHTS

CONF_CORREDOR = 0.50
CONF_TRAFEGO = 0.10


def tracking_options(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--traffic", action="store_true", help="Modo carros: linha vertical, direita para esquerda.")
    parser.add_argument("--target", help="Nome da classe a rastrear (padrão: person ou car no modo traffic).")
    parser.add_argument("--source", type=Path, help="Vídeo de entrada.")
    parser.add_argument("--weights", type=Path, help="Checkpoint YOLO.")
    parser.add_argument("--conf", type=float, help="Confiança mínima do detector.")
    parser.add_argument("--line", type=float, help="Posição relativa da linha entre 0 e 1.")
    args = parser.parse_args()
    if args.conf is None:
        args.conf = CONF_TRAFEGO if args.traffic else CONF_CORREDOR
    if args.source is None:
        if args.traffic:
            parser.error("No modo --traffic, informe --source com seu vídeo de trânsito.")
        args.source = VIDEO
    if args.weights is None:
        args.weights = BASE_WEIGHTS if args.traffic else trained_weights()
    args.target = args.target or ("car" if args.traffic else "person")
    if args.line is None:
        args.line = 0.50 if args.traffic else 0.68
    if not (0 < args.line < 1 and 0 < args.conf < 1):
        parser.error("--line e --conf devem ficar entre 0 e 1.")
    for path in (args.weights, args.source):
        if not path.is_file():
            parser.error(f"Arquivo não encontrado: {path}")
    return args


def load_detector(weights):
    model = YOLO(str(weights))
    adapt_legacy_attention(model.model)
    print(f"Checkpoint: {weights}\nClasses: {model.names}", flush=True)
    return model


def target_class_ids(model, target):
    ids = [i for i, name in model.names.items() if name == target]
    if not ids:
        raise ValueError(f"Classe {target!r} ausente do modelo. Classes disponíveis: {model.names}")
    return ids


def main():
    args = tracking_options("Rastreia com ByteTrack e conta cruzamentos uma vez por ID.")
    model = load_detector(args.weights)
    target = args.target
    class_ids = target_class_ids(model, target)
    results = model.track(
        source=str(args.source),
        tracker="bytetrack.yaml",
        device="cpu",
        conf=args.conf,
        classes=class_ids,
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
