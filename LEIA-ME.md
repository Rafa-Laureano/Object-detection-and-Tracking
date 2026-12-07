# Detecção e tracking no corredor
Um projeto PyCharm para os exercícios do Day 2 e do Day 3. O vídeo principal é `novo_video.mp4`. O detector procura a classe `person` e o ByteTrack liga as caixas entre quadros. O exemplo original com carros está em `curso/`.

## 1. Abra o projeto no Ubuntu

Extraia o ZIP em `~/PycharmProjects/`. No PyCharm, selecione **File → Open** e abra **Visao_Tracking**, a pasta que contém `preparar_ubuntu.sh`. Abra **Terminal** na parte inferior da janela. Para instalar e conferir as bibliotecas, execute o bloco abaixo uma vez, com acesso à internet.

```bash
cd ~/PycharmProjects/Visao_Tracking
bash preparar_ubuntu.sh
```

O instalador usa **Python 3.12**, PyTorch 2.7.1 para CPU, torchvision 0.22.1, Ultralytics 8.4.210, OpenCV 4.11 e lap para o ByteTrack. Cria `.venv` para visão computacional e `.venv-labelimg` para o LabelImg 1.8.6 com PyQt5. Os dois ficam dentro do mesmo projeto. Os pesos já acompanham o ZIP.

**Se o Ubuntu só encontrar Python 3.14 ou 3.15**, instale o Python 3.12 com uv. Se você já tiver `uv`, bastam as últimas duas linhas. Execute no mesmo terminal do projeto.

```bash
sudo apt update
sudo apt install pipx
pipx install uv
export PATH="$HOME/.local/bin:$PATH"
uv python install 3.12
bash preparar_ubuntu.sh
```

Em **Settings → Python Interpreter → Add Interpreter → Add Local Interpreter**, escolha o ambiente existente `Visao_Tracking/.venv/bin/python`. Em versões com outro menu, procure **Python Interpreter** nas configurações. Em **Run → Edit Configurations**, deixe o interpretador do projeto e a pasta de trabalho `Visao_Tracking`. Os comandos deste guia usam o Python do projeto explicitamente.

### Veja o resultado antes de rotular

Abra `exemplo/novo_video_com_trilhas.mp4` em um player. Para produzir o vídeo novamente, execute o comando abaixo ou clique com o botão direito em `track_trails.py` e escolha **Run**. O console mostra o caminho do novo MP4. Na primeira execução, o script já encontra `modelos/corredor.pt`.

```bash
.venv/bin/python track_trails.py
```

## 2. Extraia os frames e abra o LabelImg

O clipe tem **524 quadros**, **1024 × 576 pixels** e **17,48 s**. O script do Day 2 amostra **duas imagens por segundo**. São 35 JPEGs para rotular. No tracking, o detector volta aos 524 quadros do MP4 original.

```bash
.venv/bin/python convert_video_images.py
.venv/bin/python label_img.py
```

Os 35 JPEGs já estão em `video_frames/`. Quando o vídeo e a taxa coincidem com a extração incluída, o primeiro comando confirma a pasta existente. Se quiser acompanhar a extração desde o início, use `--output frames_do_zero`. O arquivo `extracao.json` registra a taxa, a quantidade e o vídeo de origem. O script preserva a proporção retangular.

O segundo comando abre o **LabelImg** com as anotações revisadas de `labelimg_labels/`. O próprio script aciona o ambiente gráfico. Para praticar desde a primeira caixa, feche a janela e abra novamente com outro destino. Essa pasta também poderá alimentar seu treino.

```bash
.venv/bin/python label_img.py --labels minhas_anotacoes
```

1. Confira que a pasta de imagens é `video_frames/`. Se precisar selecioná-la na interface, use **Open Dir**. Em **Change Save Dir**, selecione `labelimg_labels/` para revisar ou `minhas_anotacoes/` para fazer a atividade do zero.
2. No botão de formato, alterne até aparecer **YOLO**. Se mostrar **PascalVOC**, o salvamento produzirá XML. Abra o primeiro JPEG da lista e use **Fit Window** ou o zoom para enxergar as pessoas ao fundo.
3. Pressione **W** e desenhe uma caixa do canto superior esquerdo ao inferior direito da parte visível da pessoa. Escolha **person** e confirme. Repita para cada pessoa no quadro.
4. Pressione **Ctrl+S**, **D** para avançar e **A** para voltar. Após a primeira imagem, confira no explorador se a pasta escolhida recebeu `frame_001.txt`. O arquivo `classes.txt` deve conter somente `person`.
5. Ao reabrir um JPEG já anotado, confira as caixas antes de salvar. Se faltarem, confirme o diretório de destino e abra o JPEG novamente. Para corrigir uma caixa, selecione-a e arraste suas alças. Para remover uma duplicata, selecione a caixa incorreta e use **Delete**.

### Quando quiser rotular outra gravação

Para outro MP4 de pessoas, use um nome de pasta próprio para cada etapa. Depois de rotular e salvar todos os TXT no LabelImg, execute os dois últimos comandos. O peso gerado pode ser passado com `--weights` aos scripts de vídeo.

```bash
.venv/bin/python convert_video_images.py --source outro.mp4 --output frames_outro
.venv/bin/python label_img.py --frames frames_outro --labels rotulos_outro
.venv/bin/python prepare_dataset.py --frames frames_outro --labels rotulos_outro --dataset dataset_outro
.venv/bin/python train_and_detect.py --dataset dataset_outro
```

## 3. Como rotular este vídeo

As caixas de referência partiram de sugestões do YOLO12n pré-treinado. Revisei os 35 frames, retirei caixas sobre reflexos e duplicatas e ajustei caixas nas bordas.

**Uma caixa por pessoa real visível.** Inclua cabeça, tronco, braços, pernas e pés que aparecem no quadro. Ajuste as bordas aos extremos visíveis. Quando uma pessoa encobrir a outra, desenhe uma caixa para cada uma que puder reconhecer. Na saída pela borda, limite a caixa à imagem. Os IDs são atribuídos durante o tracking. A classe permanece `person` em todos os JPEGs.

![Quatro exemplos anotados do próprio vídeo](exemplo/como_rotular.jpg)

**O vidro à direita reflete quem está no corredor.** Deixe o reflexo sem caixa. No frame 008, existem duas pessoas no corredor, mesmo com uma silhueta a mais no vidro. No 011, há três pessoas visíveis, inclusive uma pequena parte da cabeça de quem está saindo pelo canto inferior direito. Use zoom nessa região.

**Frames 033, 034 e 035.** Revise os três individualmente. O corredor está vazio e cada JPEG deve ter um TXT de mesmo nome, com zero linhas. Se você estiver fazendo o exercício do zero e o LabelImg não gravar esses negativos, crie os arquivos depois da revisão.

```bash
touch minhas_anotacoes/frame_{033,034,035}.txt
```

**O que conferir no TXT.** Cada linha segue `classe x_centro y_centro largura altura`. As quatro medidas são frações da largura e da altura da imagem. Em `frame_003.txt` há duas linhas, ambas começando com `0`, o índice de `person`. Uma imagem sem TXT ainda precisa de revisão. A referência incluída soma **52 caixas**, distribuídas em **32 frames com pessoas** e **3 vazios**.

## 4. Monte o dataset e treine o detector

Para reproduzir o treino com as caixas incluídas ou corrigidas em `labelimg_labels/`, execute os comandos abaixo. O primeiro copia os pares imagem/rótulo e o segundo treina e valida o modelo.

```bash
.venv/bin/python prepare_dataset.py
.venv/bin/python train_and_detect.py
```

O resultado do preparo original é **28 imagens e 48 caixas de treino**, mais **7 imagens e 4 caixas de validação**. A validação ocupa o bloco contínuo de `frame_029.jpg` a `frame_035.jpg`. Você encontrará `dataset/train/images`, `dataset/train/labels`, `dataset/val/images`, `dataset/val/labels` e `dataset/classes.txt`. O script de treino escreve o `dataset/data.yaml` com o caminho atual do seu notebook.

**Para treinar com suas próprias caixas**, use a pasta que recebeu seus TXT no passo 2. Os dois comandos abaixo já deixam o seu novo detector selecionado para os scripts de vídeo. Use este bloco quando quiser trabalhar com `minhas_anotacoes/`.

```bash
.venv/bin/python prepare_dataset.py --labels minhas_anotacoes --dataset dataset_manual
.venv/bin/python train_and_detect.py --dataset dataset_manual --ativar
```

**Como o treino funciona.** O ponto de partida é `yolo12n.pt`, pré-treinado. O ajuste usa os parâmetros da aula, com **5 épocas, imgsz 320, batch 2, CPU e workers 0**. Ao terminar, o console mostra o `best.pt` da execução. O treino padrão e os treinos com `--ativar` registram esse caminho em `modelos/treino_atual.txt`. O próximo script já carrega o peso selecionado.

**Como conferir.** Abra `results.png` e `results.csv` na pasta de treino impressa no console. As previsões nas imagens de validação ficam em outra pasta informada ao final. No ZIP, `exemplo/validacao/` contém as sete previsões do treino entregue. Com confiança de 0,25, houve uma detecção em cada frame 029, 030 e 031. O modelo perdeu a pessoa parcialmente visível no 032 e deixou os três frames vazios sem caixa.

Os dois grupos vêm da mesma câmera e do mesmo clipe. Para avaliar o desempenho em outra gravação, reserve um vídeo que ficou fora do treino e da escolha dos parâmetros. Ao corrigir rótulos depois de preparar o dataset, rode o preparo em um destino novo, por exemplo `--dataset dataset_v2`, e treine com `--dataset dataset_v2 --ativar`.

## 5. Detecte, acompanhe e confira a contagem

Execute os comandos abaixo depois do treino ou use diretamente o modelo do corredor que acompanha o ZIP. Cada comando também funciona pelo botão **Run** do PyCharm.

```bash
.venv/bin/python detect_video.py
.venv/bin/python track_video.py
.venv/bin/python track_trails.py
```

| Script | Resultado | Onde abrir |
|---|---|---|
| `detect_video.py` | Caixas e confiança quadro a quadro. Limiar 0,25. | Vídeo em `runs/video_detections*/`. |
| `track_video.py` | IDs do ByteTrack no vídeo. O console registra o quadro, o ID e o total de cruzamentos. | Vídeo em `runs/tracking/`. |
| `track_trails.py` | Linha amarela e trilha das últimas 40 posições de cada ID visível. | MP4 em `runs/trails/`. |

No corredor, as pessoas caminham em direção à câmera. A linha horizontal está a **68% da altura**, aproximadamente **y = 392 px**. Conte quando o **centro da caixa** passar de cima para baixo. Cada ID contribui no máximo uma vez. Compare a contagem manual com as mensagens de `track_video.py`. Abra o vídeo de trilhas para ver a posição da linha.

### Compare os dois limiares da aula

```bash
.venv/bin/python track_video.py --conf 0.10
.venv/bin/python track_video.py --conf 0.50
```

Com o peso incluído, **0,10 produziu seis cruzamentos**. Com **0,50 foram cinco**, o mesmo total da observação visual. Por isso o corredor usa 0,50 como padrão. Nessa execução os cruzamentos ocorreram nos quadros **54, 82, 200, 275 e 366**, numerados a partir de 1. Para comparar as trilhas, rode também `track_trails.py --conf 0.10`. A contagem é de cruzamentos. O total de IDs vistos pode ser maior quando uma pessoa recebe um novo ID.

**Para outro vídeo de pessoas**, o modelo treinado já aceita um novo arquivo. Os caminhos entre aspas abaixo são exemplos para substituir pelos seus. Ajuste `--line` à altura em que o centro da caixa cruza na nova cena. Para refazer o treino com outro clipe, use pastas distintas na extração, no LabelImg e no preparo.

```bash
.venv/bin/python detect_video.py --source "/caminho/outro.mp4"
.venv/bin/python track_trails.py --source "/caminho/outro.mp4" --line 0.68
```

## 6. Reproduza o exercício original de trânsito

A pasta `curso/` reúne o vídeo principal, o clipe alternativo de carros, a imagem de rua, as seis imagens de teste, o dataset original, os checkpoints e os dois roteiros do professor. Os programas executáveis ficam na raiz do projeto.

```bash
.venv/bin/python detect_one.py
.venv/bin/python predict.py --source curso/predict --weights curso/detector_day2.pt
.venv/bin/python detect_video.py --source curso/traffic_video.mp4 --weights curso/detector_day2.pt
.venv/bin/python track_video.py --traffic
.venv/bin/python track_trails.py --traffic
```

No modo `--traffic`, os scripts carregam `curso/traffic_video.mp4` e o `curso/best.pt` original do Day 3. A contagem usa a classe `car`, linha vertical no centro, sentido direita → esquerda e confiança 0,10. No teste, o script processou os 480 quadros e registrou dois cruzamentos. Para repetir a comparação da aula, acrescente `--conf 0.50`.

**Outros exercícios do Day 2.** `Car_video_images.py` extrai 61 imagens do clipe alternativo. O comando abaixo extrai 39 do clipe principal. Para treinar com o material rotulado pelo professor, aponte `--dataset` para `curso/dataset`. Esse conjunto possui dez classes. O arquivo de classe única `curso/labelimg_classes.txt` serve para a atividade de rotular apenas carros.

```bash
.venv/bin/python Car_video_images.py
.venv/bin/python convert_video_images.py --source curso/traffic_video.mp4 --output frames_traffic
.venv/bin/python train_and_detect.py --dataset curso/dataset
```

### Se algo interromper o exercício

- **O botão Run indica Python 3.15 ou falta torch.** Selecione `.venv/bin/python` no projeto e na configuração de execução. Confira o caminho exibido no fim de `preparar_ubuntu.sh`.
- **Erro de desenho, zoom ou rolagem no LabelImg.** Abra pelo `label_img.py` deste projeto. Ele aplica as correções de coordenadas inteiras do curso no ambiente do rotulador. Se o Qt mencionar o plugin `xcb`, use uma sessão gráfica do Ubuntu e instale as bibliotecas abaixo.
- **Rótulo ausente ou classe inválida.** Confira o nome-base do JPEG, o formato YOLO, o diretório de salvamento e a linha única `person` em `labelimg_labels/classes.txt` (ou na pasta manual). No corredor, toda caixa começa com 0.
- **Quer repetir com o peso entregue depois de outro treino.** Passe `--weights modelos/corredor.pt` no script de detecção ou tracking. O console imprime o checkpoint em uso.

```bash
sudo apt install libgl1 libxcb-xinerama0 libxcb-cursor0 libxkbcommon-x11-0
```

Documentação de apoio · [Instalação do PyTorch](https://pytorch.org/get-started/previous-versions/) · [Python com uv](https://docs.astral.sh/uv/guides/install-python/) · [LabelImg](https://github.com/HumanSignal/labelImg) · [Tracking com Ultralytics](https://docs.ultralytics.com/modes/track/).
