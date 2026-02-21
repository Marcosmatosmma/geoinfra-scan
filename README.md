# GeoInfra 360 — Sistema de Levantamento Rodoviário Automatizado

> **Versão:** 1.0.0  
> **Plataforma:** Linux (Ubuntu) — execução embarcada em veículo  
> **Objetivo:** Inspecionar rodovias em movimento, detectar defeitos como **buracos** e **trincas**, medir geometrias e exportar relatório **LVC (Levantamento Visual Contínuo)**.

---

## 📋 Visão Geral

O GeoInfra 360 é um sistema de inspeção rodoviária que combina LiDAR, câmera de alta resolução e inteligência artificial para coletar, processar e classificar automaticamente defeitos de pavimento durante o deslocamento do veículo. Os dados são georreferenciados e exportados no formato padrão LVC para entrega técnica.

```
VLP-16 (LiDAR UDP) ──┐
                      ├──► Computador embarcado (Python + CUDA)
Raspberry Pi 5 (câm) ─┘         │
         │                       ├── Fusão LiDAR + Câmera
         │ API Flask (HTTP)       ├── Detecção YOLO (buracos/trincas) ← próxima fase
         │ stream MJPEG           ├── Georreferenciamento GPS
         └───────────────────────└── Relatório LVC
```

---

## 🔧 Hardware Necessário

| Componente | Modelo | Função |
|---|---|---|
| **LiDAR** | Velodyne VLP-16 | Nuvem de pontos 3D — geometria da via |
| **Câmera** | Raspberry Pi Camera Module 3 (via Raspberry Pi 5) | Imagem colorida 1920×1080 em tempo real |
| **Servidor de câmera** | Raspberry Pi 5 | Expõe stream MJPEG via API Flask na rede local |
| **Computador embarcado** | Notebook com GPU NVIDIA (CUDA) | Processamento, fusão, inferência YOLO |

### Configuração de rede

| Dispositivo | IP | Porta |
|---|---|---|
| VLP-16 (LiDAR) | `192.168.1.201` | `2368` (UDP dados) |
| Raspberry Pi 5 (câmera) | `192.168.1.202` | `5000` (HTTP stream) |
| Computador embarcado | `192.168.1.100` | — |

O Raspberry Pi 5 roda uma **API Flask** que captura os frames da câmera e os publica como stream **MJPEG** acessível via:

```
GET http://192.168.1.202:5000/api/stream
```

O computador embarcado lê o stream em tempo real via HTTP (`requests` + parsing de marcadores JPEG `SOI/EOI`), sem latência de disco. A comunicação é feita por **cabo de rede (Ethernet)**, garantindo baixa latência e banda suficiente para 1920×1080 a 30 FPS.

---

## 🗂 Estrutura do Projeto

```
geoinfra_360/
├── requirements.txt                  # Dependências Python
├── README.md
├── src/
│   ├── main.py                       # Entrypoint principal (futuro)
│   │
│   ├── velodyne/                     # Módulo de aquisição LiDAR
│   │   ├── capture.py                # Captura UDP em background (thread-safe)
│   │   ├── decoder.py                # Decodificação dos pacotes VLP-16
│   │   ├── point_cloud.py            # Buffer thread-safe de nuvem de pontos
│   │   ├── visualizer_open3d.py      # Visualizador Open3D (subprocesso)
│   │   ├── view_pcd.py               # Visualizador de arquivos PCD/PLY salvos
│   │   ├── dashboard.ipynb           # Dashboard interativo do LiDAR
│   │   └── capturas/                 # Nuvens salvas (.pcd, .ply, .csv)
│   │
│   ├── calibracao/                   # Calibração intrínseca da câmera
│   │   ├── calibracao_camera.ipynb   # Notebook guiado de calibração
│   │   ├── calibracao_camera.yaml    # Parâmetros K, dist_coeffs (RMS 0.48 px)
│   │   └── imagens/                  # Fotos do tabuleiro usadas na calibração
│   │
│   ├── fusao/                        # Fusão LiDAR + câmera
│   │   ├── fusao_lidar_camera.ipynb  # Calibração extrínseca + fusão tempo real
│   │   └── fusao_lidar_camera.yaml   # R, T extrínsecos salvos
│   │
│   ├── processamento-img/            # Processamento de câmera
│   │   ├── camera_dashboard.ipynb    # Dashboard do stream de câmera
│   │   └── camera_stream.py          # Utilitários de captura MJPEG
│   │
│   └── processamento-yolo/           # ← Próxima fase
│       └── (a implementar)
└── .github/
    └── copilot-instructions.md       # Diretrizes do projeto para IA
```

---

## 🧪 Técnicas Utilizadas

### Aquisição LiDAR
- **Protocolo UDP** — pacotes de 1206 bytes a ~700 pacotes/s
- **Decodificação binária** do frame VLP-16: 12 blocos × 32 pontos por pacote
- **Buffer circular thread-safe** para captura contínua sem perda de frames
- **SO_REUSEPORT** no socket para permitir múltiplos módulos receberem simultaneamente

### Calibração de Câmera
- **Método Zhang (OpenCV)** com tabuleiro de xadrez 9×7
- 74 imagens capturadas em diferentes ângulos e distâncias
- **RMS = 0.4809 px** — precisão subpixel
- Parâmetros salvos em YAML: matriz K (fx, fy, cx, cy) + 5 coeficientes de distorção (k1, k2, p1, p2, k3)

### Fusão LiDAR + Câmera (Calibração Extrínseca)
- **Projeção de pontos 3D → pixels**: `P_cam = R × P_lidar + T` seguido de `cv2.projectPoints`
- **Convenção de Euler ZYX** (roll, pitch, yaw) para a matriz de rotação R
- Calibração interativa via sliders com autoescala de colormap (percentil 5–95)
- 6 presets de montagem + snap automático por setor (frente/trás/direita/esquerda)
- **Ferramenta de medição por clique**: clique em 2 pontos LiDAR → distância 3D real em metros

### Visualização 3D
- **Open3D** para renderização em tempo real da nuvem de pontos em janela nativa
- Colorização por: altura Z, distância, intensidade, intensidade×dist², híbrido
- Subprocesso independente (Open3D exige thread principal no Linux/X11)

---

## 📦 Bibliotecas Utilizadas

| Biblioteca | Versão | Uso |
|---|---|---|
| `numpy` | ≥1.26 | Álgebra linear, matrizes R/T, operações na nuvem |
| `opencv-python` | ≥4.9 | Calibração, projeção de pontos, decodificação JPEG |
| `open3d` | ≥0.18 | Visualização 3D interativa, salvar PCD/PLY |
| `matplotlib` | ≥3.8 | Gráficos da nuvem, visualização 2D/3D |
| `ipympl` | ≥0.10 | Backend matplotlib interativo no Jupyter (clique na imagem) |
| `ipywidgets` | ≥8.1 | Interface interativa nos notebooks |
| `pyyaml` | ≥6.0 | Leitura/escrita de arquivos de calibração YAML |
| `requests` | ≥2.31 | Leitura do stream MJPEG da câmera |
| `jupyter` / `ipykernel` | — | Ambiente de notebooks |
| `plotly` | — | Gráficos interativos no dashboard |

---

## 🚀 Como Instalar

### 1. Pré-requisitos

- Linux Ubuntu 22.04+ com GPU NVIDIA
- Python 3.12+
- CUDA Toolkit instalado (`nvcc --version`)
- Acesso à rede local com VLP-16 e Raspberry Pi 5

### 2. Clonar o repositório

```bash
git clone <URL_DO_REPOSITORIO>
cd geoinfra_360
```

### 3. Criar e ativar o ambiente virtual

```bash
python3 -m venv venv
source venv/bin/activate
```

### 4. Instalar as dependências

```bash
pip install -r requirements.txt
```

### 5. Configurar a rede

Garanta que a interface de rede está configurada com IP `192.168.1.100`:

```bash
# Verificar
ip addr show
# Configurar (se necessário)
sudo ip addr add 192.168.1.100/24 dev eth0
```

---

## 📷 Calibração da Câmera

> Execute uma vez antes de usar o sistema. Os parâmetros já estão salvos em `src/calibracao/calibracao_camera.yaml` (RMS = 0.4809 px).

Para recalibrar:

1. Imprima o tabuleiro `src/calibracao/tabuleiro_calibracao_9x7.png` em papel rígido A4
2. Abra `src/calibracao/calibracao_camera.ipynb`
3. Execute célula por célula:
   - **Célula 1** — imports
   - **Célula 2** — inicia captura guiada (pressione `ESPAÇO` para fotografar, `Q` para encerrar)
   - **Célula 3** — detecta os cantos do tabuleiro
   - **Célula 4** — calcula K e dist_coeffs (objetivo: RMS < 1.0 px)
   - **Célula 5** — exibe mapa de erro por imagem
   - **Célula 6** — salva `calibracao_camera.yaml`

---

## 🔗 Fusão LiDAR + Câmera

1. Abra `src/fusao/fusao_lidar_camera.ipynb`
2. Execute as células em ordem:
   - **Célula 1** — imports e dependências
   - **Célula 2** — carrega calibração intrínseca
   - **Célula 3** — captura e visualiza a nuvem bruta (3 figuras: XY/YZ, setores, 3D interativo)
   - **Célula 4** — ajuste interativo de R e T com sliders (snapshots estáticos)
   - **Célula 5** — fusão em tempo real (~10 FPS, LiDAR + câmera simultâneos)
   - **Célula 6** — salva `fusao_lidar_camera.yaml`
   - **Célula 7** — ferramenta de medição por clique (distância 3D real)

---

## 📊 Dashboard LiDAR

Abra `src/velodyne/dashboard.ipynb` e execute todas as células:

- **▶ Sensor** — inicia visualizador Open3D com o VLP-16 conectado
- **🔵 Demo** — nuvem sintética para testes sem sensor
- Salvar nuvens em PCD, PLY ou CSV
- Gravar sessão contínua com timestamp

---

## 🗺 Fases do Projeto

| Fase | Status | Descrição |
|---|---|---|
| **1 — LiDAR** | ✅ Concluída | Captura UDP, decodificação, visualização Open3D, dashboard |
| **2 — Câmera** | ✅ Concluída | Stream MJPEG via Raspberry Pi 5 + API Flask, calibração intrínseca |
| **3 — Fusão** | ✅ Concluída | Calibração extrínseca R/T, projeção LiDAR→câmera, medição por clique |
| **4 — YOLO** | 🔲 Próxima fase | Detecção de buracos e trincas com YOLOv8/v11 em `src/processamento-yolo/` |
| **5 — GPS** | 🔲 Pendente | Georreferenciamento dos eventos detectados |
| **6 — Relatório LVC** | 🔲 Pendente | Exportação do Levantamento Visual Contínuo |

---

## 🔮 Próxima Fase — Detecção YOLO

A fase 4 integrará um modelo **YOLOv8** (ou YOLOv11) treinado especificamente para defeitos de pavimento:

- **Classes alvo:** buraco, trinca longitudinal, trinca transversal, afundamento, remendo
- **Pipeline:** frame câmera → YOLO (bbox + classe + confiança) → enriquecimento com profundidade LiDAR → GPS → banco de dados
- **Saída:** coordenada geográfica + imagem anotada + métricas geométricas (área estimada, profundidade)
- **Treinamentos** serão salvos em `treinamentos/`

---

## 📄 Relatório LVC

O **Levantamento Visual Contínuo (LVC)** é o padrão técnico brasileiro para inspeção de pavimentos (DNIT/IPR). O sistema irá gerar automaticamente:

- Identificação e localização por km/m
- Classificação dos defeitos por tipo e severidade
- Índice de Condição do Pavimento (ICP)
- Exportação em formato compatível com as normas DNIT

---

## 🤝 Contribuição

```
src/velodyne/     → módulos de captura e visualização LiDAR
src/calibracao/   → notebooks de calibração de câmera
src/fusao/        → notebooks de fusão LiDAR + câmera
src/processamento-yolo/ → (a implementar) detecção de defeitos
```

Siga as diretrizes em `.github/copilot-instructions.md`:
- Todo arquivo Python deve ter comentários explicativos
- Toda dependência nova deve ser adicionada ao `requirements.txt`
- Código modular: separar captura, processamento e visualização

---

*GeoInfra 360 — Inspeção rodoviária inteligente, dado a dado, quilômetro a quilômetro.*
