
import argparse
import math
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

PROJECT = Path(__file__).resolve().parent


def box_count(label, class_count):
    count = 0
    for number, line in enumerate(label.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"{label}:{number}: esperado ID cx cy largura altura.")
        class_id = int(fields[0])
        x, y, width, height = map(float, fields[1:])
        if not 0 <= class_id < class_count:
            raise ValueError(f"{label}:{number}: ID de classe inválido.")
        # LabelImg arredonda as quatro coordenadas normalizadas a seis casas.
        eps = 0.000002
        if not (0 < width <= 1 and 0 < height <= 1
                and -eps <= x - width / 2 and x + width / 2 <= 1 + eps
                and -eps <= y - height / 2 and y + height / 2 <= 1 + eps):
            raise ValueError(f"{label}:{number}: caixa vazia ou fora da imagem.")
        count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description="Confere os rótulos YOLO e monta train/val.")
    parser.add_argument("--frames", type=Path, default=PROJECT / "video_frames")
    parser.add_argument("--labels", type=Path, default=PROJECT / "labelimg_labels")
    parser.add_argument("--classes", type=Path, default=PROJECT / "labelimg_classes.txt")
    parser.add_argument("--dataset", type=Path, default=PROJECT / "dataset")
    args = parser.parse_args()

    images = sorted(args.frames.glob("frame_*.jpg"), key=lambda p: int(p.stem.split("_")[-1]))
    if len(images) < 2:
        parser.error(f"Extraia pelo menos duas imagens em {args.frames}.")
    if not args.classes.is_file():
        parser.error(f"Arquivo de classes não encontrado: {args.classes}")
    names = args.classes.read_text(encoding="utf-8-sig").splitlines()
    classes = args.labels / "classes.txt"
    if not names or any(not n.strip() for n in names) or len(set(names)) != len(names):
        parser.error(f"Confira a lista de classes em {args.classes}.")
    if not classes.is_file() or classes.read_text(encoding="utf-8-sig").splitlines() != names:
        parser.error(f"A ordem das classes em {classes} precisa coincidir com {args.classes}.")

    pairs = [(image, args.labels / f"{image.stem}.txt") for image in images]
    missing = [label.name for _, label in pairs if not label.is_file()]
    if missing:
        parser.error(f"Faltam {len(missing)} rótulos YOLO, incluindo {', '.join(missing[:5])}.")
    counts = [box_count(label, len(names)) for _, label in pairs]
    # Janela contínua de validação, como em prepare_car_dataset.py do Day 2.
    val_count = math.ceil(len(images) * 7 / 39)
    total = sum(counts)
    for end in range(len(images), val_count - 1, -1):
        start = end - val_count
        val_boxes = sum(counts[start:end])
        if 0 < val_boxes < total:
            break
    else:
        parser.error("Inclua objetos em frames suficientes para ter caixas em treino e validação.")

    splits = {"train": pairs[:start] + pairs[end:], "val": pairs[start:end]}
    dataset = args.dataset.resolve()
    if dataset.exists():
        parser.error(f"{dataset} já existe. Use --dataset dataset_v2 ou renomeie a pasta anterior.")
    dataset.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dataset.parent) as temp:
        staging = Path(temp) / "dataset"
        for split, items in splits.items():
            image_dir = staging / split / "images"
            label_dir = staging / split / "labels"
            image_dir.mkdir(parents=True)
            label_dir.mkdir()
            for image, label in items:
                copy2(image, image_dir / image.name)
                copy2(label, label_dir / label.name)
        copy2(classes, staging / "classes.txt")
        staging.rename(dataset)
    print(f"train: {len(splits['train'])} imagens, {total - val_boxes} caixas")
    print(f"val: {val_count} imagens, {val_boxes} caixas ({images[start].name} a {images[end-1].name})")
    print(f"Dataset: {dataset}")


if __name__ == "__main__":
    main()
