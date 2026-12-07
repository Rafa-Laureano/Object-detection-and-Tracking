from pathlib import Path

PROJECT = Path(__file__).resolve().parent
VIDEO = PROJECT / "novo_video.mp4"
COURSE = PROJECT / "curso"
MODEL_DIR = PROJECT / "modelos"


def trained_weights():
    # Cada treino do corredor registra o caminho real, inclusive os sufixos do Ultralytics.
    pointer = MODEL_DIR / "treino_atual.txt"
    if pointer.is_file():
        weights = PROJECT / pointer.read_text(encoding="utf-8").strip()
        if not weights.is_file():
            raise FileNotFoundError(f"Peso do treino movido: {weights}. Use --weights com o caminho correto.")
        return weights
    return MODEL_DIR / "corredor.pt"
