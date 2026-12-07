"""Shared project paths and model selection."""
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
VIDEO = PROJECT / "assets" / "novo_video.mp4"
BASE_WEIGHTS = PROJECT / "models" / "yolo12n.pt"
MODEL_DIR = PROJECT / "modelos"
COURSE = PROJECT / "curso"  # Optional legacy course assets; not distributed.


def trained_weights():
    """Use the active custom model, or the included pretrained model."""
    pointer = MODEL_DIR / "treino_atual.txt"
    if pointer.is_file():
        weights = PROJECT / pointer.read_text(encoding="utf-8").strip()
        if not weights.is_file():
            raise FileNotFoundError(
                f"Peso do treino não encontrado: {weights}. "
                "Use --weights models/yolo12n.pt ou remova o arquivo modelos/treino_atual.txt."
            )
        return weights
    if not BASE_WEIGHTS.is_file():
        raise FileNotFoundError(f"Modelo pré-treinado não encontrado: {BASE_WEIGHTS}")
    return BASE_WEIGHTS
