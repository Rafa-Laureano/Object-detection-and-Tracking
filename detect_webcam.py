"""Detecta pessoas ao vivo com o modelo e o ambiente do projeto Visao_Tracking."""

import argparse
from pathlib import Path

import cv2

from projeto import trained_weights
from track_video import load_detector


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="Índice da webcam (padrão: 0).")
    parser.add_argument("--weights", type=Path, help="Usar outro checkpoint com a classe person.")
    parser.add_argument("--conf", type=float, default=0.25, help="Confiança mínima (padrão: 0.25).")
    args = parser.parse_args()
    if args.camera < 0 or not 0 < args.conf <= 1:
        parser.error("Use um índice de câmera não negativo e uma confiança entre 0 e 1.")

    weights = args.weights or trained_weights()
    if not weights.is_file():
        parser.error(f"Checkpoint não encontrado: {weights}")
    model = load_detector(weights)
    people = [i for i, name in model.names.items() if name == "person"]
    if not people:
        parser.error("O checkpoint selecionado precisa incluir a classe 'person'.")

    title = "Webcam | Pessoas | Q ou Esc para sair"
    camera = cv2.VideoCapture(args.camera)
    try:
        if not camera.isOpened():
            parser.exit(1, f"Não foi possível abrir a câmera {args.camera}. "
                           "Feche outros aplicativos que usam a webcam ou tente --camera 1.\n")
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        while True:
            ok, frame = camera.read()
            if not ok:
                parser.exit(1, "A webcam parou de enviar imagens. Confira a conexão.\n")
            result = model.predict(frame, classes=people, conf=args.conf, imgsz=320,
                                   device="cpu", verbose=False)[0]
            cv2.imshow(title, result.plot())
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
