import argparse
from pathlib import Path

from predict import predict_and_save
from projeto import VIDEO, trained_weights


def main():
    parser = argparse.ArgumentParser(description="Salva um vídeo com caixas de detecção.")
    parser.add_argument("--source", type=Path, default=VIDEO)
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()
    predict_and_save(args.source, args.weights or trained_weights(), args.conf, "video_detections", video=True)


if __name__ == "__main__":
    main()
