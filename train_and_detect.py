import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import yaml
from ultralytics import YOLO

from predict import predict_and_save
from prepare_dataset import box_count as count_boxes
from projeto import BASE_WEIGHTS, MODEL_DIR
from checkpoint_compat import adapt_legacy_attention

PROJECT = Path(__file__).resolve().parent
DATASET = PROJECT / "dataset"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def check_split(dataset, split, class_count):
    split_dir = dataset / split
    nested = (split_dir / "images").is_dir()
    image_dir = split_dir / "images" if nested else split_dir
    label_dir = split_dir / "labels" if nested else split_dir

    images = sorted(
        path for path in image_dir.glob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not images:
        raise ValueError(f"No images found in {image_dir}")

    box_count = 0
    for image in images:
        label = label_dir / f"{image.stem}.txt"
        if not label.is_file():
            raise FileNotFoundError(f"Missing label for {image.name}: {label}")

        box_count += count_boxes(label, class_count)

    if box_count == 0:
        raise ValueError(f"No labeled objects found in {split}.")

    print(f"{split}: {len(images)} images, {box_count} boxes")
    return image_dir, {image.stem for image in images}


def main():
    parser = argparse.ArgumentParser(description="Treina o YOLO12n e salva a validação.")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--ativar", action="store_true",
                        help="Usar também este dataset alternativo como modelo padrão do corredor.")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs deve ser pelo menos 1")
    if not 0 < args.conf <= 1:
        parser.error("--conf deve estar entre 0 e 1.")
    dataset = args.dataset.resolve()
    classes_file = dataset / "classes.txt"
    if not classes_file.is_file():
        parser.error(f"Dataset não preparado: {classes_file}. Execute prepare_dataset.py primeiro.")
    names = [
        line.strip()
        for line in classes_file.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    if not names:
        raise ValueError("classes.txt is empty.")

    print("Classes:", dict(enumerate(names)))
    train_dir, train_stems = check_split(dataset, "train", len(names))
    val_dir, val_stems = check_split(dataset, "val", len(names))
    overlapping = train_stems & val_stems
    if overlapping:
        raise ValueError(f"Imagens nos dois splits: {', '.join(sorted(overlapping))}")

    config = dataset / "data.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "path": dataset.as_posix(),
                "train": train_dir.relative_to(dataset).as_posix(),
                "val": val_dir.relative_to(dataset).as_posix(),
                "names": names,
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    model = YOLO(str(BASE_WEIGHTS))
    adapt_legacy_attention(model.model)
    model.train(
        data=str(config),
        epochs=args.epochs,
        imgsz=320,
        batch=2,
        device="cpu",
        workers=0,
        project=str(PROJECT / "runs"),
        name=f"treino_{dataset.name}",
        plots=True,
    )

    best_weights = model.trainer.save_dir / "weights" / "best.pt"
    print(f"\nBest weights: {best_weights}")

    if dataset == DATASET or args.ativar:
        MODEL_DIR.mkdir(exist_ok=True)
        pointer = MODEL_DIR / "treino_atual.txt"
        with NamedTemporaryFile(mode="w", dir=MODEL_DIR, encoding="utf-8", delete=False) as tmp:
            tmp.write(best_weights.relative_to(PROJECT).as_posix() + "\n")
        Path(tmp.name).replace(pointer)

    predict_and_save(val_dir, best_weights, args.conf, f"validacao_{model.trainer.save_dir.name}")


if __name__ == "__main__":
    main()
