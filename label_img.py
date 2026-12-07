import argparse
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from shutil import copy2
import subprocess
import sys


PROJECT = Path(__file__).resolve().parent
# LabelImg 1.8.6 passes floats to Qt methods which expect integers.
CANVAS_FIXES = {
    "p.drawLine(self.prev_point.x(), 0, self.prev_point.x(), self.pixmap.height())":
        "p.drawLine(int(self.prev_point.x()), 0, int(self.prev_point.x()), self.pixmap.height())",
    "p.drawLine(0, self.prev_point.y(), self.pixmap.width(), self.prev_point.y())":
        "p.drawLine(0, int(self.prev_point.y()), self.pixmap.width(), int(self.prev_point.y()))",
    "p.drawRect(left_top.x(), left_top.y(), rect_width, rect_height)":
        "p.drawRect(int(left_top.x()), int(left_top.y()), int(rect_width), int(rect_height))",
}
SCROLL_FIXES = {
    "bar.setValue(bar.value() + bar.singleStep() * units)":
        "bar.setValue(round(bar.value() + bar.singleStep() * units))",
    "self.zoom_widget.setValue(value)": "self.zoom_widget.setValue(round(value))",
    "h_bar.setValue(new_h_bar_value)": "h_bar.setValue(round(new_h_bar_value))",
    "v_bar.setValue(new_v_bar_value)": "v_bar.setValue(round(new_v_bar_value))",
}


def apply_qt_fixes(source, replacements):
    original = source.read_text(encoding="utf-8")
    updated = original
    for old_line, new_line in replacements.items():
        updated = updated.replace(old_line, new_line)
    if updated == original:
        return

    compile(updated, str(source), "exec")
    backup = source.with_suffix(".py.bak")
    if not backup.exists():
        copy2(source, backup)
    temporary = source.with_suffix(".tmp")
    temporary.write_text(updated, encoding="utf-8")
    temporary.replace(source)


def main():
    parser = argparse.ArgumentParser(description="Abre o LabelImg nos frames do projeto.")
    parser.add_argument("--frames", type=Path, default=PROJECT / "video_frames")
    parser.add_argument("--labels", type=Path, default=PROJECT / "labelimg_labels")
    parser.add_argument("--classes", type=Path, default=PROJECT / "labelimg_classes.txt")
    args = parser.parse_args()
    frames, labels, classes = args.frames.resolve(), args.labels.resolve(), args.classes.resolve()
    if not any(frames.glob("frame_*.jpg")) or not classes.is_file():
        parser.error("Confira a pasta de frames e o arquivo de classes.")

    # Permite iniciar pelo botão Run do PyCharm com o interpretador principal.
    gui_python = PROJECT / ".venv-labelimg" / "bin" / "python"
    if gui_python.is_file() and Path(sys.prefix) != gui_python.parent.parent:
        subprocess.run([str(gui_python), __file__, *sys.argv[1:]], check=True)
        return
    try:
        package = distribution("labelImg")
    except PackageNotFoundError:
        parser.error("Rode bash preparar_ubuntu.sh para instalar o LabelImg em .venv-labelimg.")

    apply_qt_fixes(package.locate_file("libs/canvas.py"), CANVAS_FIXES)
    apply_qt_fixes(package.locate_file("labelImg/labelImg.py"), SCROLL_FIXES)
    labels.mkdir(exist_ok=True, parents=True)
    saved_classes = labels / "classes.txt"
    if saved_classes.exists():
        if saved_classes.read_text(encoding="utf-8-sig").splitlines() != classes.read_text(encoding="utf-8-sig").splitlines():
            parser.error(f"A lista de classes de {labels} é diferente. Escolha outra pasta de rótulos.")
    else:
        copy2(classes, saved_classes)
    print(f"Salve em formato YOLO nesta pasta: {labels}", flush=True)
    subprocess.run(
        [sys.executable, "-m", "labelImg.labelImg", str(frames), str(classes), str(labels)],
        cwd=PROJECT,
        check=True,
    )


if __name__ == "__main__":
    main()
