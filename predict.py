import argparse
from pathlib import Path

from ultralytics import YOLO

from checkpoint_compat import adapt_legacy_attention
from projeto import PROJECT, trained_weights


def predict_and_save(source, weights, conf, name, *, video=False):
    if not 0 < conf <= 1:
        raise ValueError("A confiança deve estar entre 0 e 1.")
    for path in (source, weights):
        if not path.exists():
            raise FileNotFoundError(path)

    print(f"Checkpoint: {weights}")
    model = YOLO(str(weights))
    if adapt_legacy_attention(model.model):
        print("Checkpoint antigo adaptado para inferência nesta execução.")
    print(f"Classes: {model.names}")
    results = model.predict(
        source=str(source),
        device="cpu",
        imgsz=320,
        conf=conf,
        save=True,
        stream=True,
        project=str(PROJECT / "runs"),
        name=name,
        verbose=False,
    )
    frames = 0
    boxes = 0
    for result in results:
        frames += 1
        boxes += len(result.boxes)
        if not video:
            print(f"{Path(result.path).name}: {len(result.boxes)} detecções")

    if video:
        output_dir = Path(model.predictor.save_dir)
        videos = sorted(
            path for path in output_dir.iterdir()
            if path.suffix.lower() in {".avi", ".mp4"} and path.stat().st_size > 0
        )
        if not videos:
            raise RuntimeError(f"Nenhum vídeo foi salvo em {output_dir}")
        print(f"{frames} frames processados, {boxes} caixas no total.")
        for path in videos:
            print(f"Vídeo anotado: {path}")
    print(f"Resultados salvos em: {model.predictor.save_dir}")


def main():
    parser = argparse.ArgumentParser(description="Executa o YOLO nas imagens escolhidas.")
    parser.add_argument("--source", type=Path, default=PROJECT / "video_frames")
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()
    predict_and_save(args.source, args.weights or trained_weights(), args.conf, "predict_images")


if __name__ == "__main__":
    main()
