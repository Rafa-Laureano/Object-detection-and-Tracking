from pathlib import Path

from ultralytics import YOLO


PROJECT = Path(__file__).resolve().parent


def main():
    model = YOLO(str(PROJECT / "yolo12n.pt"))
    result = model.predict(str(PROJECT / "curso" / "street.png"), device="cpu", conf=0.25)[0]
    output = PROJECT / "runs" / "street" / "street_detected.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    result.save(filename=str(output))

    for box in result.boxes:
        name = result.names[int(box.cls.item())]
        coordinates = [round(value) for value in box.xyxy[0].tolist()]
        print(f"{name} | {box.conf.item():.2f} | {coordinates}")
    print(f"Imagem anotada: {output}")


if __name__ == "__main__":
    main()
