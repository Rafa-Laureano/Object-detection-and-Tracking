import argparse
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

from projeto import PROJECT, VIDEO


def extract_frames(video_path, output_folder, images_per_second=2):
    if not video_path.is_file():
        raise FileNotFoundError(f"Vídeo ausente: {video_path}")
    if not math.isfinite(images_per_second) or images_per_second <= 0:
        raise ValueError("A taxa de amostragem precisa ser positiva.")
    with video_path.open("rb") as video_file:
        digest = hashlib.file_digest(video_file, "sha256").hexdigest()
    manifest = output_folder / "extracao.json"
    if output_folder.exists() and any(output_folder.iterdir()):
        if manifest.is_file():
            info = json.loads(manifest.read_text(encoding="utf-8"))
            count = info["frames"]
            expected = {f"frame_{i:03d}.jpg" for i in range(1, count + 1)}
            actual = {p.name for p in output_folder.glob("frame_*.jpg") if p.stat().st_size}
            if (info["sha256"] == digest and info["imagens_por_segundo"] == images_per_second
                    and actual == expected):
                print(f"{count} frames deste vídeo já estão em {output_folder}.")
                return
        raise ValueError(f"{output_folder} contém outra extração. Escolha uma pasta nova com --output.")

    output_folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_folder.parent) as temp:
        staging = Path(temp) / "frames"
        staging.mkdir()
        video = cv2.VideoCapture(str(video_path))
        saved_count = 0
        frame_index = 0
        try:
            fps = video.get(cv2.CAP_PROP_FPS)
            if not video.isOpened() or not math.isfinite(fps) or fps <= 0:
                raise RuntimeError(f"OpenCV não conseguiu ler o vídeo e seu FPS: {video_path}")
            while True:
                success, frame = video.read()
                if not success:
                    break
                next_sample_frame = round(saved_count * fps / images_per_second)
                if frame_index >= next_sample_frame:
                    output_path = staging / f"frame_{saved_count + 1:03d}.jpg"
                    if not cv2.imwrite(str(output_path), frame):
                        raise OSError(f"Erro ao salvar {output_path}")
                    saved_count += 1
                frame_index += 1
        finally:
            video.release()
        if not saved_count:
            raise RuntimeError("Nenhum frame lido.")
        info = {"arquivo": video_path.name, "sha256": digest, "imagens_por_segundo": images_per_second,
                "fps_opencv": fps, "quadros_lidos": frame_index, "frames": saved_count}
        (staging / manifest.name).write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        staging.replace(output_folder)
    print(f"{saved_count} imagens salvas em {output_folder} ({frame_index} quadros lidos).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extrai imagens JPEG no tamanho original.")
    parser.add_argument("--source", type=Path, default=VIDEO)
    parser.add_argument("--output", type=Path, default=PROJECT / "video_frames")
    parser.add_argument("--fps", type=float, default=2, help="Imagens amostradas por segundo.")
    args = parser.parse_args()
    extract_frames(args.source, args.output, args.fps)
