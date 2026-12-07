# Object Detection and Tracking with YOLO12

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLO12-0756F5)](https://docs.ultralytics.com/models/yolo12/)
[![OpenCV](https://img.shields.io/badge/OpenCV-4.11-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![Tracking](https://img.shields.io/badge/Tracker-ByteTrack-555555)](https://docs.ultralytics.com/modes/track/)

Tutorial prático de **visão computacional com Python**: detecte pessoas em imagens e vídeos, acompanhe seus movimentos com IDs, desenhe trajetórias e conte cruzamentos de uma linha virtual. Aprenda também a preparar um dataset e treinar um detector personalizado.

O exemplo principal utiliza um vídeo de corredor e YOLO12n. O projeto pode ser adaptado a carros e outras classes. Não é necessário possuir GPU nem experiência prévia em deep learning para começar.

**Português** | [English quick-start guide](docs/README.en.md)

## Sumário

- [1. Conceitos básicos](#1-conceitos-básicos)
- [2. Instalação](#2-instalação)
- [3. Primeiro teste: sem treinamento](#3-primeiro-teste-sem-treinamento)
- [4. Treine seu próprio detector](#4-treine-seu-próprio-detector)
- [5. Use outro vídeo ou classe](#5-use-outro-vídeo-ou-classe)
- [6. Estrutura do projeto](#6-estrutura-do-projeto)
- [7. Solução de problemas](#7-solução-de-problemas)

## 1. Conceitos básicos

| Conceito | O que significa? |
| --- | --- |
| Detecção | O YOLO identifica a classe e a posição de cada objeto em uma imagem. |
| Bounding box | Retângulo que delimita a parte visível de um objeto. |
| Confiança | Pontuação do detector; o limiar `--conf` descarta previsões de baixa confiança. |
| Tracking | O ByteTrack associa detecções em quadros sucessivos e atribui IDs temporários. |
| Trajetória | Sequência de centros das caixas associadas ao mesmo ID. |
| Fine-tuning | Ajuste de um modelo pré-treinado usando imagens anotadas para uma tarefa específica. |

```mermaid
flowchart LR
    A[Vídeo ou imagem] --> B[YOLO12n]
    B --> C[Detecções e caixas]
    C --> D[ByteTrack]
    D --> E[IDs e trajetórias]
    E --> F[Contagem de cruzamentos]
```

A detecção trabalha quadro a quadro; o tracking usa a sequência temporal. Um ID não representa uma identidade pessoal permanente.

## 2. Instalação

### 2.1 Requisitos

- Python **3.12** (recomendado para as versões fixadas).
- Git, terminal e conexão à internet para instalar dependências.
- Ubuntu/Linux é o ambiente de referência. PyCharm ou VS Code são opcionais.
- Webcam opcional para detecção ao vivo. Não é necessária uma placa de vídeo.

### 2.2 Baixe o projeto

Abra um terminal:

```bash
git clone https://github.com/Rafa-Laureano/Object-detection-and-Tracking.git
cd Object-detection-and-Tracking
```

O vídeo de exemplo e o modelo YOLO12n já estão no repositório. Os frames, rótulos, datasets e resultados são gerados durante o tutorial.

### 2.3 Ubuntu: instalação recomendada

Confira a versão com `python3.12 --version`. No Ubuntu 24.04, caso necessário:

```bash
sudo apt update
sudo apt install git python3.12 python3.12-venv libgl1 libglib2.0-0t64
```

Se sua distribuição não disponibilizar o Python 3.12, use [uv](https://docs.astral.sh/uv/getting-started/installation/):

```bash
sudo apt install pipx
pipx install uv
export PATH="$HOME/.local/bin:$PATH"
uv python install 3.12
```

Na pasta do projeto, execute:

```bash
bash preparar_ubuntu.sh
source .venv/bin/activate
```

O instalador cria dois ambientes isolados: `.venv` para visão computacional e `.venv-labelimg` para a ferramenta de anotação. Ele instala o PyTorch para CPU e confere as dependências. Em outros Ubuntu/Debian, o pacote GLib pode se chamar `libglib2.0-0`.

### 2.4 Instalação manual (Windows ou Linux)

Em Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

No Windows, use PowerShell, com o Python 3.12 instalado:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Se o PowerShell bloquear a ativação, use `.venv\Scripts\python.exe` no lugar de `python` ou abra o Prompt de Comando e execute `.venv\Scripts\activate.bat`.

Depois de ativar o ambiente (ambos os sistemas):

```bash
python -m pip install --upgrade pip
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
```

Para rotular no Windows, instale o LabelImg no próprio ambiente ativo: `python -m pip install -r requirements-labelimg.txt`. Para Linux, prefira o instalador da seção anterior. As instruções Windows são uma alternativa, não uma execução validada neste projeto.

### 2.5 O que estamos instalando?

| Biblioteca | Finalidade |
| --- | --- |
| PyTorch 2.7.1 + torchvision 0.22.1 | Execução e treinamento da rede neural. |
| Ultralytics 8.4.210 | Interface Python do YOLO e integração com ByteTrack. |
| OpenCV 4.11 | Leitura de imagens, vídeos, webcam e desenho de trajetórias. |
| NumPy 1.26.4 | Operações numéricas. |
| PyYAML 6.0.3 | Criação da configuração do dataset. |
| lap 0.5.14 | Associação entre detecções para o tracking. |
| LabelImg 1.8.6 / PyQt5 | Interface gráfica para criar bounding boxes e rótulos YOLO. |

Confira o ambiente:

```bash
python -c "import sys, torch, cv2, ultralytics; print(sys.version); print(torch.__version__, cv2.__version__, ultralytics.__version__)"
```

**PyCharm:** abra a pasta clonada em File → Open. Em Settings → Python Interpreter, selecione o interpretador existente `.venv/bin/python` (Linux) ou `.venv\Scripts\python.exe` (Windows). Use o terminal da IDE para os comandos abaixo.

## 3. Primeiro teste: sem treinamento

Você pode executar esta etapa imediatamente após a instalação. O modelo padrão é o YOLO12n pré-treinado; depois de um treinamento padrão, os scripts passam a usar o checkpoint personalizado. Para repetir o teste original a qualquer momento, acrescente `--weights models/yolo12n.pt`.

### 3.1 Detecção de objetos

```bash
python detect_video.py
```

Abra o vídeo anotado na pasta `runs/video_detections*/` (o caminho exato é mostrado no terminal). O detector pré-treinado reconhece várias classes COCO; um modelo personalizado reconhece as classes do próprio dataset.

### 3.2 Tracking e contagem de pessoas

```bash
python track_video.py
```

O ByteTrack acompanha apenas a classe `person` por padrão. O vídeo com IDs fica em `runs/tracking/`. O terminal mostra os IDs que cruzaram a linha horizontal, de cima para baixo. A linha está a 68% da altura da imagem; cada ID é contado no máximo uma vez.

### 3.3 Visualize as trajetórias

```bash
python track_trails.py
```

Abra o MP4 em `runs/trails/`. As linhas coloridas mostram até 40 posições recentes de cada ID visível e a linha amarela indica o ponto de referência para a contagem. A contagem numérica é fornecida pelo script anterior.

### 3.4 Use uma imagem ou sua webcam

```bash
python convert_video_images.py
python detect_one.py
python predict.py
```

O primeiro comando extrai imagens do vídeo, o segundo analisa a primeira imagem e o terceiro processa todas as imagens extraídas. Os resultados ficam em `runs/single_image/` e `runs/predict_images*/`.

Para detectar pessoas ao vivo:

```bash
python detect_webcam.py
```

Pressione **Q** ou **Esc** para sair. Use `--camera 1` caso a câmera padrão não seja a desejada. A webcam exige uma sessão gráfica.

## 4. Treine seu próprio detector

Esta etapa é opcional para quem só quer executar a demonstração, mas ensina o fluxo completo de aprendizado supervisionado.

```mermaid
flowchart TD
    A[Extrair frames] --> B[Anotar bounding boxes]
    B --> C[Validar e dividir dataset]
    C --> D[Treinar YOLO12n]
    D --> E[Validar e selecionar best.pt]
    E --> F[Detectar e rastrear]
```

### 4.1 Extraia imagens do vídeo

```bash
python convert_video_images.py
```

Por padrão, são amostradas duas imagens por segundo. Os JPEGs aparecem em `video_frames/`, preservando a resolução original. O arquivo `extracao.json` registra a origem e a taxa de extração.

### 4.2 Rotule as imagens com LabelImg

```bash
python label_img.py
```

Na interface gráfica:

1. Confirme a pasta de imagens `video_frames/` e o destino `labelimg_labels/` (Open Dir / Change Save Dir).
2. Alterne o formato de anotação até aparecer **YOLO** (não PascalVOC).
3. Pressione **W** e desenhe um retângulo ajustado ao objeto. Escolha a classe `person`. Rotule cada pessoa real visível, incluindo as parcialmente visíveis, mas não reflexos no vidro.
4. Pressione **Ctrl+S** para salvar. Use **D** e **A** para avançar e voltar.
5. Repita para todas as imagens. Confira se cada JPEG possui um TXT de mesmo nome e se `classes.txt` contém `person`.

Uma imagem realmente vazia deve ter um TXT vazio; caso o LabelImg não o crie, crie-o manualmente **somente após revisar a imagem**. Um TXT ausente é considerado uma anotação pendente.

Exemplo de rótulo YOLO (`frame_001.txt`):

```text
0 0.500000 0.450000 0.200000 0.600000
```

Os cinco valores representam, respectivamente, ID da classe (0 = person), centro X, centro Y, largura e altura da caixa, normalizados pelo tamanho da imagem. O exemplo é ilustrativo, não uma anotação real do vídeo.

### 4.3 Prepare o dataset

```bash
python prepare_dataset.py
```

O script valida os rótulos e separa aproximadamente 82% das imagens para treino e 18% para validação, mantendo uma janela temporal contínua na validação. Ambos os grupos precisam conter caixas válidas.

```text
dataset/
├── classes.txt
├── train/
│   ├── images/
│   └── labels/
└── val/
    ├── images/
    └── labels/
```

O script não sobrescreve um dataset existente. Para repetir após corrigir os rótulos, use `python prepare_dataset.py --dataset dataset_v2`.

### 4.4 Treine o modelo

```bash
python train_and_detect.py
```

O treinamento parte dos pesos pré-treinados do YOLO12n e usa 5 épocas, resolução de entrada 320, batch 2, CPU e workers 0. A configuração `data.yaml` é gerada automaticamente no dataset. Cinco épocas servem para demonstração, não garantem um modelo generalizável.

Para treinar por mais épocas ou usar o dataset alternativo:

```bash
python train_and_detect.py --epochs 20
# Ou, para o dataset alternativo criado anteriormente:
python train_and_detect.py --dataset dataset_v2 --epochs 20 --ativar
```

Confira o caminho impresso para `best.pt`, os gráficos e métricas em `runs/treino_*/` (por exemplo, `results.csv` e `results.png`, quando gerados) e as imagens previstas em `runs/validacao_*/`.

Precisão indica a proporção de detecções corretas entre as previstas; recall indica a proporção de objetos reais encontrados. O mAP resume o desempenho de detecção sob critérios de sobreposição das caixas. Treino e validação do mesmo vídeo são apenas uma demonstração: reserve gravações independentes para avaliar generalização.

### 4.5 Execute novamente com o modelo treinado

```bash
python detect_video.py
python track_video.py
python track_trails.py
```

O treino padrão grava o caminho do novo checkpoint em `modelos/treino_atual.txt`. Você também pode passar o caminho de um `best.pt` explicitamente usando `--weights`. Para voltar ao modelo base, utilize `--weights models/yolo12n.pt`.

## 5. Use outro vídeo ou classe

Para usar o seu vídeo de pessoas, substitua o nome de exemplo pelo caminho real:

```bash
python detect_video.py --source "meu_video.mp4"
python track_video.py --source "meu_video.mp4" --conf 0.50 --line 0.68
python track_trails.py --source "meu_video.mp4" --conf 0.50 --line 0.68
```

Para carros, forneça um vídeo de trânsito próprio. O modo `--traffic` usa a classe `car`, o modelo pré-treinado por padrão, e conta cruzamentos da direita para a esquerda em uma linha vertical.

```bash
python track_video.py --traffic --source "transito.mp4"
python track_trails.py --traffic --source "transito.mp4"
```

Para treinar outra classe, crie um arquivo `minhas_classes.txt` com um nome por linha (por exemplo, `car`). Mantenha a ordem dos nomes em todas as etapas e anote seus próprios frames:

```bash
python convert_video_images.py --source "transito.mp4" --output frames_carros
python label_img.py --frames frames_carros --labels rotulos_carros --classes minhas_classes.txt
python prepare_dataset.py --frames frames_carros --labels rotulos_carros --classes minhas_classes.txt --dataset dataset_carros
python train_and_detect.py --dataset dataset_carros
```

Depois do treino, use `--weights` com o caminho real do checkpoint impresso pelo terminal:

```bash
python track_video.py --traffic --source "transito.mp4" --weights "runs/treino_dataset_carros/weights/best.pt"
```

| Parâmetro | Efeito |
| --- | --- |
| `--source` | Escolhe a imagem ou vídeo de entrada. |
| `--weights` | Seleciona o checkpoint YOLO (.pt). |
| `--conf` | Limiar de confiança; compare valores como 0.10 e 0.50. |
| `--line` | Posição relativa da linha (entre 0 e 1). |
| `--target` | Nome da classe rastreada, disponível nos dois scripts de tracking. |
| `--traffic` | Linha vertical e sentido direita → esquerda. Sem ele, linha horizontal e sentido cima → baixo. |

Use `python track_video.py --help` para ver as opções. IDs podem mudar após oclusões, e limiares diferentes alteram detecções e contagens; o resultado não equivale necessariamente ao número real de pessoas distintas. Os exemplos são educacionais.

## 6. Estrutura do projeto

```text
Object-detection-and-Tracking/
├── assets/
│   └── novo_video.mp4          # Vídeo de demonstração
├── models/
│   └── yolo12n.pt              # Modelo pré-treinado
├── docs/
│   ├── README.en.md
│   └── legacy/                 # Material histórico da aula
├── convert_video_images.py     # Extração de frames
├── label_img.py                # Anotação manual
├── labelimg_classes.txt        # Classes do exemplo
├── prepare_dataset.py          # Validação e divisão dos dados
├── train_and_detect.py         # Treinamento e validação
├── detect_one.py               # Uma imagem
├── predict.py                  # Pasta de imagens
├── detect_video.py             # Detecção em vídeo
├── detect_webcam.py            # Detecção ao vivo
├── track_video.py              # IDs e contagem de cruzamentos
├── track_trails.py             # Trajetórias
├── Car_video_images.py         # Extração de vídeo de trânsito
├── projeto.py                  # Caminhos e seleção de pesos
├── checkpoint_compat.py        # Compatibilidade de pesos YOLO12 antigos
├── preparar_ubuntu.sh          # Instalação automatizada
├── requirements.txt
├── requirements-labelimg.txt
└── README.md
```

Pastas geradas localmente: `video_frames/`, `labelimg_labels/`, `dataset/`, `runs/` e `modelos/`. Elas não são necessárias para começar a demonstração e não devem ser adicionadas ao Git. O material antigo em `docs/legacy/` descreve um pacote de aula maior, não incluído integralmente aqui.

## 7. Solução de problemas

| Problema | Solução |
| --- | --- |
| `ModuleNotFoundError` | Ative o ambiente correto e instale os requirements. |
| Python incompatível | Use Python 3.12 e recrie o ambiente se ele foi criado com outra versão. |
| LabelImg não abre / Qt xcb | Em Linux, use uma sessão gráfica e instale `libgl1 libxcb-xinerama0 libxcb-cursor0 libxkbcommon-x11-0`. |
| Erro de rótulos | Confira os arquivos TXT, seus nomes e a ordem das classes. |
| Dataset já existe | Use `--dataset dataset_v2` e depois treine com o mesmo caminho. |
| Checkpoint ausente | Use `--weights models/yolo12n.pt` ou confira o caminho do peso treinado. |
| Vídeo não abre | Confira o caminho e o codec; use preferencialmente MP4 compatível com OpenCV. |
| Webcam indisponível | Feche outros apps que a utilizam e tente `--camera 1`. |

## Referências e próximos passos

- [YOLO12 — Ultralytics](https://docs.ultralytics.com/models/yolo12/)
- [ByteTrack e tracking — Ultralytics](https://docs.ultralytics.com/modes/track/)
- [Datasets YOLO](https://docs.ultralytics.com/datasets/detect/)
- [OpenCV](https://docs.opencv.org/4.x/)
- [PyTorch](https://pytorch.org/get-started/previous-versions/)
- [LabelImg](https://github.com/HumanSignal/labelImg)

**Autora:** [Rafaella Laureano Dias](https://github.com/Rafa-Laureano).

Projeto educacional. Utilize vídeos que você tenha autorização para processar e compartilhar. Consulte as licenças dos componentes e pesos de terceiros antes de redistribuí-los ou usá-los comercialmente; não há licença própria declarada neste repositório.
