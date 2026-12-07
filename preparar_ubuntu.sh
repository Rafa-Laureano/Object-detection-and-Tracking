#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

# Cria ambientes portáveis por reinstalação, com o Python 3.12 do curso.
for env_dir in .venv .venv-labelimg; do
    if [[ ! -x "$env_dir/bin/python" ]]; then
        if command -v python3.12 >/dev/null && python3.12 -c 'import ensurepip' 2>/dev/null; then
            python3.12 -m venv "$env_dir"
        elif command -v uv >/dev/null; then
            uv venv --python 3.12 --seed "$env_dir"
        else
            echo "Instale Python 3.12 com venv ou use a opção uv da seção de instalação do README.md." >&2
            exit 1
        fi
    fi
    "$env_dir/bin/python" -c 'import sys; assert sys.version_info[:2] == (3, 12), f"Ambiente deve usar Python 3.12: {sys.executable} usa {sys.version}"'
done

.venv/bin/python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements.txt
.venv-labelimg/bin/python -m pip install -r requirements-labelimg.txt
.venv/bin/python -m pip check
.venv-labelimg/bin/python -m pip check
.venv/bin/python -c 'import sys, torch, torchvision, cv2, yaml, ultralytics, lap; print(sys.executable, torch.__version__, torchvision.__version__, cv2.__version__, ultralytics.__version__, lap.__version__)'
.venv-labelimg/bin/python -c 'from labelImg.labelImg import MainWindow; from PyQt5.QtCore import QT_VERSION_STR; print("LabelImg / Qt", QT_VERSION_STR)'
