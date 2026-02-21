"""
visualizer_open3d.py — Visualizador em tempo real para Velodyne VLP-16 usando Open3D.

Execução:
    python visualizer_open3d.py [--host HOST] [--port PORT] [--max-points N]
    python visualizer_open3d.py --demo          # modo de teste sem sensor

Argumentos (opcionais):
    --host        IP local de escuta UDP    (padrão: 0.0.0.0 = todas as interfaces)
    --port        Porta UDP do VLP-16       (padrão: 2368)
    --max-points  Máximo de pontos exibidos  (padrão: 300000)
    --demo        Gera nuvem de pontos sintética para testar a visualização
    --save-dir    Pasta de destino para arquivos salvos (padrão: ./capturas)
    --color       Modo de cor: z | dist | intensity     (padrão: z)
    --cmap        Colormap matplotlib                    (padrão: turbo)
    --dmin        Distância mínima exibida em metros     (padrão: 0.1)
    --dmax        Distância máxima exibida em metros     (padrão: 40.0)
    --plow        Percentil inferior para normalização   (padrão: 2)
    --phigh       Percentil superior para normalização   (padrão: 98)

Comunicação com o notebook via stdin (comandos de texto simples):
    save_pcd      → salva nuvem atual em .pcd
    save_ply      → salva nuvem atual em .ply
    save_csv      → salva nuvem atual em .csv (x,y,z,i)
    screenshot    → salva captura da janela (.png)
    record_start  → inicia gravação de frames
    record_stop   → para gravação
    clear         → limpa acumulador
    stats         → força impressão de estatísticas

Saída de métricas via stdout (JSON-lines, prefixo "METRICS:"):
    {"pkts_s": 123, "pts_s": 28000, "total_pts": 345000,
     "displayed": 300000, "dist_min": 0.5, "dist_max": 18.2,
     "dist_mean": 6.3, "density": 450.2,
     "w": 3.2, "h": 2.4, "d": 1.8,
     "recording": false, "saved": "nuvem_20260219_153045.pcd"}
"""

import argparse
import json
import os
import select
import signal
import sys
import threading
import time
import traceback
from datetime import datetime

import matplotlib.cm as _cm
import numpy as np
import open3d as o3d

# ── Garante que os módulos do projeto estejam no path ───────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)


# ════════════════════════════════════════════════════════════════════════════
# ARGUMENTOS DE LINHA DE COMANDO
# ════════════════════════════════════════════════════════════════════════════
def _parse_args():
    parser = argparse.ArgumentParser(description='VLP-16 Open3D Visualizer')
    parser.add_argument('--host',       default='0.0.0.0',
                        help='IP local UDP (padrão: todas as interfaces)')
    parser.add_argument('--port',       default=2368, type=int,
                        help='Porta UDP')
    parser.add_argument('--max-points', default=300_000, type=int,
                        help='Máximo de pontos acumulados exibidos')
    parser.add_argument('--demo',       action='store_true',
                        help='Modo demo: nuvem sintética sem sensor')
    parser.add_argument('--save-dir',   default='capturas',
                        help='Pasta de destino para arquivos salvos')
    parser.add_argument('--color',      default='z',
                        choices=['z', 'dist', 'intensity', 'int_dist', 'hybrid'],
                        help='Modo de colorização: z | dist | intensity | int_dist | hybrid (padrão: z)')
    parser.add_argument('--cmap',       default='turbo',
                        help='Colormap matplotlib (padrão: turbo)')
    parser.add_argument('--dmin',       default=0.1, type=float,
                        help='Distância mínima exibida em metros (padrão: 0.1)')
    parser.add_argument('--dmax',       default=40.0, type=float,
                        help='Distância máxima exibida em metros (padrão: 40.0)')
    parser.add_argument('--plow',       default=2, type=float,
                        help='Percentil inferior para normalização (padrão: 2)')
    parser.add_argument('--phigh',      default=98, type=float,
                        help='Percentil superior para normalização (padrão: 98)')
    return parser.parse_args()


# ════════════════════════════════════════════════════════════════════════════
# BUFFER DE ACUMULAÇÃO (thread-safe)
# ════════════════════════════════════════════════════════════════════════════
class PointAccumulator:
    """
    Acumula pontos de múltiplos pacotes UDP.
    Mantém contagem de pacotes e pontos para cálculo de throughput.
    """

    def __init__(self, max_points: int = 300_000):
        self.max_points   = max_points
        self._lock        = threading.Lock()
        self._chunks      = []       # list[ndarray (N,4)]
        self._total_pts   = 0        # pontos acumulados desde o início
        self._total_pkts  = 0        # pacotes recebidos desde o início
        # Contadores para taxa instantânea (janela de 1 s)
        self._win_pts     = 0
        self._win_pkts    = 0
        self._win_ts      = time.time()
        # Snapshot das taxas (atualizado a cada segundo)
        self.rate_pts_s   = 0.0
        self.rate_pkts_s  = 0.0

    # ── Adição de pontos ─────────────────────────────────────────────────────
    def add(self, pts: np.ndarray):
        """Adiciona array (N,4) — x,y,z,intensidade — ao acumulador."""
        if pts is None or len(pts) == 0:
            return
        with self._lock:
            self._chunks.append(pts.astype(np.float32))
            n = len(pts)
            self._total_pts  += n
            self._total_pkts += 1
            self._win_pts    += n
            self._win_pkts   += 1
            # Atualiza taxas a cada segundo
            now = time.time()
            dt  = now - self._win_ts
            if dt >= 1.0:
                self.rate_pts_s  = self._win_pts  / dt
                self.rate_pkts_s = self._win_pkts / dt
                self._win_pts    = 0
                self._win_pkts   = 0
                self._win_ts     = now

    # ── Leitura de pontos ────────────────────────────────────────────────────
    def get_xyzrgbi(self) -> np.ndarray | None:
        """
        Retorna array (M, 4) com sub-amostragem se > max_points.
        Colunas: x, y, z, intensidade.
        """
        with self._lock:
            if not self._chunks:
                return None
            all_pts = np.concatenate(self._chunks, axis=0)

        if len(all_pts) > self.max_points:
            idx     = np.random.choice(len(all_pts), self.max_points, replace=False)
            all_pts = all_pts[idx]
        return all_pts  # (M, 4)

    def clear(self):
        with self._lock:
            self._chunks.clear()

    # ── Propriedades de contagem ─────────────────────────────────────────────
    @property
    def total_pts(self):
        return self._total_pts

    @property
    def total_pkts(self):
        return self._total_pkts


# ════════════════════════════════════════════════════════════════════════════
# MÉTRICAS — calcula e publica via stdout
# ════════════════════════════════════════════════════════════════════════════
def _compute_metrics(acc: PointAccumulator, data: np.ndarray | None,
                     recording: bool, saved: str | None) -> dict:
    """
    Calcula métricas da nuvem de pontos e do sensor.
    Retorna dicionário com todos os indicadores.
    """
    metrics: dict = {
        'pkts_s':    round(acc.rate_pkts_s, 1),
        'pts_s':     round(acc.rate_pts_s,  0),
        'total_pts': acc.total_pts,
        'displayed': 0,
        'dist_min':  None,
        'dist_max':  None,
        'dist_mean': None,
        'density':   None,
        'w':         None,   # largura  (X span) em metros
        'h':         None,   # altura   (Z span) em metros
        'd':         None,   # depth    (Y span) em metros
        'recording': recording,
        'saved':     saved,
    }

    if data is None or len(data) == 0:
        return metrics

    xyz = data[:, :3]
    metrics['displayed'] = len(xyz)

    # Distâncias a partir da origem (distância euclidiana 3D)
    dists = np.linalg.norm(xyz, axis=1)
    metrics['dist_min']  = round(float(dists.min()),  2)
    metrics['dist_max']  = round(float(dists.max()),  2)
    metrics['dist_mean'] = round(float(dists.mean()), 2)

    # Densidade estimada: pontos por metro²  (baseada em Z ~ plano horizontal)
    x_span = float(xyz[:, 0].max() - xyz[:, 0].min())
    y_span = float(xyz[:, 1].max() - xyz[:, 1].min())
    area   = x_span * y_span
    metrics['density'] = round(len(xyz) / area, 1) if area > 0 else None

    # Dimensões da bounding box
    metrics['w'] = round(x_span, 2)
    metrics['d'] = round(y_span, 2)
    metrics['h'] = round(float(xyz[:, 2].max() - xyz[:, 2].min()), 2)

    return metrics


def _publish_metrics(metrics: dict):
    """Imprime métricas como JSON-line com prefixo METRICS: para o notebook."""
    line = 'METRICS:' + json.dumps(metrics)
    print(line, flush=True)


# ════════════════════════════════════════════════════════════════════════════
# THREAD DE CAPTURA — sensor real
# ════════════════════════════════════════════════════════════════════════════
class CaptureThread(threading.Thread):
    """Captura pacotes UDP do VLP-16, decodifica e alimenta o acumulador."""

    def __init__(self, host: str, port: int, accumulator: PointAccumulator):
        super().__init__(name='vlp-capture', daemon=True)
        self._host        = host
        self._port        = port
        self._accumulator = accumulator
        self._stop_evt    = threading.Event()

    def run(self):
        try:
            from capture import VelodyneCapture
            from decoder import decode_packet_fast
        except ImportError as exc:
            print(f'[capture] ERRO import: {exc}', flush=True)
            return

        try:
            cap = VelodyneCapture(host=self._host, port=self._port)
            cap.start()
            print(f'[capture] Socket em {self._host}:{self._port}', flush=True)
        except OSError as exc:
            print(f'[capture] ERRO ao abrir socket: {exc}', flush=True)
            return

        print('[capture] Aguardando pacotes UDP …', flush=True)

        try:
            while not self._stop_evt.is_set():
                pkt = cap.get_packet(timeout=0.05)
                if pkt is None:
                    continue
                pts = decode_packet_fast(pkt)
                if pts is not None:
                    self._accumulator.add(pts)
        except Exception:
            print('[capture] ERRO inesperado:', flush=True)
            traceback.print_exc()
        finally:
            cap.stop()
            print('[capture] Thread encerrada.', flush=True)

    def stop(self):
        self._stop_evt.set()


# ════════════════════════════════════════════════════════════════════════════
# THREAD DE GRAVAÇÃO — salva frames consecutivos
# ════════════════════════════════════════════════════════════════════════════
class RecordThread(threading.Thread):
    """
    Grava frames da nuvem de pontos de forma contínua.
    Cada frame é um arquivo .pcd numerado na pasta de destino.
    """

    def __init__(self, accumulator: PointAccumulator, save_dir: str):
        super().__init__(name='vlp-record', daemon=True)
        self._accumulator = accumulator
        self._save_dir    = save_dir
        self._stop_evt    = threading.Event()
        self.frame_count  = 0
        self.session_dir  = ''

    def run(self):
        """Salva um frame por segundo até stop() ser chamado."""
        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.session_dir = os.path.join(self._save_dir, f'sessao_{ts}')
        os.makedirs(self.session_dir, exist_ok=True)
        print(f'[record] Gravando em {self.session_dir}', flush=True)

        while not self._stop_evt.is_set():
            data = self._accumulator.get_xyzrgbi()
            if data is not None and len(data) > 0:
                xyz  = data[:, :3]
                pcd  = o3d.geometry.PointCloud()
                pcd.points = o3d.utility.Vector3dVector(xyz)
                fname = os.path.join(self.session_dir, f'frame_{self.frame_count:06d}.pcd')
                o3d.io.write_point_cloud(fname, pcd)
                self.frame_count += 1
                print(f'[record] Frame {self.frame_count} salvo.', flush=True)
            time.sleep(1.0)

        print(f'[record] Gravação encerrada. {self.frame_count} frames salvos em {self.session_dir}', flush=True)

    def stop(self):
        self._stop_evt.set()


# ════════════════════════════════════════════════════════════════════════════
# THREAD DEMO — nuvem sintética (testa visualização sem sensor)
# ════════════════════════════════════════════════════════════════════════════
class DemoThread(threading.Thread):
    """Gera nuvem cilíndrica + piso girando — simula varredura VLP-16."""

    def __init__(self, accumulator: PointAccumulator):
        super().__init__(name='vlp-demo', daemon=True)
        self._accumulator = accumulator
        self._stop_evt    = threading.Event()

    def run(self):
        print('[demo] Gerando nuvem de pontos sintética …', flush=True)
        angle = 0.0
        frame = 0

        while not self._stop_evt.is_set():
            # Piso plano com ruído
            n_f = 800
            pts_floor = np.column_stack([
                np.random.uniform(-10, 10, n_f),
                np.random.uniform(-10, 10, n_f),
                np.random.normal(0.0, 0.02, n_f),
                np.full(n_f, 50.0),
            ]).astype(np.float32)

            # Parede cilíndrica girando
            n_w   = 600
            theta = np.random.uniform(0, 2 * np.pi, n_w)
            r     = np.random.uniform(4.0, 5.0, n_w)
            pts_wall = np.column_stack([
                r * np.cos(theta + angle),
                r * np.sin(theta + angle),
                np.random.uniform(-0.5, 2.5, n_w),
                np.full(n_w, 150.0),
            ]).astype(np.float32)

            # Bloco central (simula obstáculo)
            n_o = 200
            pts_obj = np.column_stack([
                np.random.uniform(-0.5, 0.5, n_o),
                np.random.uniform(-0.5, 0.5, n_o),
                np.random.uniform(0.0, 1.8, n_o),
                np.full(n_o, 200.0),
            ]).astype(np.float32)

            self._accumulator.add(np.vstack([pts_floor, pts_wall, pts_obj]))

            if frame > 0 and frame % 50 == 0:
                self._accumulator.clear()

            angle += 0.05
            frame += 1
            time.sleep(0.033)

        print('[demo] Thread encerrada.', flush=True)

    def stop(self):
        self._stop_evt.set()


# ════════════════════════════════════════════════════════════════════════════
# COLORIZAÇÃO DINÂMICA — suporta dist, z e intensity com percentis
# ════════════════════════════════════════════════════════════════════════════

def _build_lut(cmap_name: str, n: int = 256) -> np.ndarray:
    """Pré-computa tabela RGB (n, 3) para o colormap solicitado."""
    try:
        lut = _cm.get_cmap(cmap_name)(np.linspace(0, 1, n))[:, :3]
    except (ValueError, AttributeError):
        lut = _cm.turbo(np.linspace(0, 1, n))[:, :3]
    return lut.astype(np.float64)


def _normalize_pct(values: np.ndarray, plow: float, phigh: float) -> np.ndarray:
    """Normaliza para [0,1] usando percentis — robusto a outliers."""
    v_lo = np.percentile(values, plow)
    v_hi = np.percentile(values, phigh)
    span = v_hi - v_lo
    if span < 1e-9:
        return np.full(len(values), 0.5, dtype=np.float64)
    return np.clip((values - v_lo) / span, 0.0, 1.0)


class Colorizer:
    """
    Coloriza arrays (N,4) do acumulador segundo o modo escolhido.

    Modos:
        z         → altura no eixo Z
        dist      → distância euclidiana ao sensor (√x²+y²+z²)
        intensity → canal de intensidade (coluna 3 do array)
        int_dist  → intensidade corrigida pela distância (int × dist²)
                    compensa a queda física do sinal com a distância
        hybrid    → cor = altura Z (via colormap) × brilho = intensidade
                    combina informação geométrica e radiométrica
    """

    def __init__(self, mode: str, cmap: str,
                 dmin: float, dmax: float,
                 plow: float, phigh: float):
        self.mode   = mode
        self.dmin   = dmin
        self.dmax   = dmax
        self.plow   = plow
        self.phigh  = phigh
        self._lut   = _build_lut(cmap)
        print(f'[color] modo={mode}  cmap={cmap}  '
              f'dmin={dmin}  dmax={dmax}  p={plow}-{phigh}', flush=True)

    def colorize(self, data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Recebe array (N,4) — x,y,z,i.
        Retorna (xyz_filt, colors) onde xyz_filt é (M,3) e colors é (M,3).

        No modo dist aplica filtro dmin/dmax.
        Nos outros modos retorna todos os pontos.
        """
        xyz   = data[:, :3]
        inten = data[:, 3]

        if self.mode == 'dist':
            # ── Filtra por distância e coloriza por dist ─────────────────────
            dist = np.linalg.norm(xyz, axis=1)
            mask = (dist >= self.dmin) & (dist <= self.dmax)
            xyz  = xyz[mask]
            dist = dist[mask]
            if len(xyz) == 0:
                return xyz, np.zeros((0, 3))
            t = _normalize_pct(dist, self.plow, self.phigh)
            idx    = (t * (len(self._lut) - 1)).astype(np.int32)
            colors = self._lut[idx]

        elif self.mode == 'intensity':
            # ── Coloriza pela intensidade bruta ──────────────────────────────
            t      = _normalize_pct(inten, self.plow, self.phigh)
            idx    = (t * (len(self._lut) - 1)).astype(np.int32)
            colors = self._lut[idx]

        elif self.mode == 'int_dist':
            # ── Intensidade corrigida pela distância: int × dist² ────────────
            # Compensa a queda física do retorno laser com a distância
            dist        = np.linalg.norm(xyz, axis=1)
            corrected   = inten * (dist ** 2)
            t      = _normalize_pct(corrected, self.plow, self.phigh)
            idx    = (t * (len(self._lut) - 1)).astype(np.int32)
            colors = self._lut[idx]

        elif self.mode == 'hybrid':
            # ── Híbrido: cor = Z (colormap), brilho = intensidade ────────────
            # Combina geometria (Z) e radiometria (intensidade num único pixel)
            t_z        = _normalize_pct(xyz[:, 2], self.plow, self.phigh)
            idx        = (t_z * (len(self._lut) - 1)).astype(np.int32)
            base_color = self._lut[idx]                          # (N,3) hue
            # Brilho varia entre 0.15 (escuro) e 1.0 (pleno)
            brightness  = 0.15 + 0.85 * _normalize_pct(inten, self.plow, self.phigh)
            colors      = np.clip(base_color * brightness[:, None], 0.0, 1.0)

        else:  # z (padrão)
            # ── Coloriza pela altura Z ───────────────────────────────────────
            t      = _normalize_pct(xyz[:, 2], self.plow, self.phigh)
            idx    = (t * (len(self._lut) - 1)).astype(np.int32)
            colors = self._lut[idx]

        return xyz, colors


# ════════════════════════════════════════════════════════════════════════════
# OPERAÇÕES DE SALVAMENTO
# ════════════════════════════════════════════════════════════════════════════
def _make_pcd_object(data: np.ndarray) -> o3d.geometry.PointCloud | None:
    """Cria objeto Open3D PointCloud a partir de array (N,4)."""
    if data is None or len(data) == 0:
        return None
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(data[:, :3])
    return pcd


def save_pointcloud(data: np.ndarray, save_dir: str, fmt: str) -> str | None:
    """
    Salva a nuvem de pontos atual no formato especificado.

    Parâmetros
    ----------
    data     : array (N,4) — x,y,z,i
    save_dir : pasta de destino (criada se não existir)
    fmt      : 'pcd', 'ply' ou 'csv'

    Retorna o caminho do arquivo salvo ou None em caso de falha.
    """
    if data is None or len(data) == 0:
        print('[save] Nuvem vazia — nada a salvar.', flush=True)
        return None

    os.makedirs(save_dir, exist_ok=True)
    ts    = datetime.now().strftime('%Y%m%d_%H%M%S')
    fname = os.path.join(save_dir, f'nuvem_{ts}.{fmt}')

    try:
        if fmt in ('pcd', 'ply'):
            pcd = _make_pcd_object(data)
            o3d.io.write_point_cloud(fname, pcd)
        elif fmt == 'csv':
            np.savetxt(fname, data, delimiter=',',
                       header='x,y,z,intensity', comments='', fmt='%.4f')
        print(f'[save] Salvo: {fname}', flush=True)
        return os.path.basename(fname)
    except Exception as exc:
        print(f'[save] ERRO ao salvar: {exc}', flush=True)
        return None


def save_screenshot(vis: o3d.visualization.Visualizer, save_dir: str) -> str | None:
    """
    Captura a janela Open3D e salva como PNG.

    Retorna o nome do arquivo salvo ou None em caso de falha.
    """
    os.makedirs(save_dir, exist_ok=True)
    ts    = datetime.now().strftime('%Y%m%d_%H%M%S')
    fname = os.path.join(save_dir, f'screenshot_{ts}.png')
    try:
        vis.capture_screen_image(fname, do_render=True)
        print(f'[screenshot] Salvo: {fname}', flush=True)
        return os.path.basename(fname)
    except Exception as exc:
        print(f'[screenshot] ERRO: {exc}', flush=True)
        return None


# ════════════════════════════════════════════════════════════════════════════
# LEITOR DE STDIN — processa comandos do notebook sem bloquear o loop principal
# ════════════════════════════════════════════════════════════════════════════
class StdinCommandReader(threading.Thread):
    """
    Lê comandos de texto do stdin (enviados pelo notebook via proc.stdin)
    e os coloca em uma fila para o loop principal processar com segurança.
    """

    def __init__(self):
        super().__init__(name='stdin-reader', daemon=True)
        import queue
        self._queue = queue.Queue()

    def run(self):
        for line in sys.stdin:
            cmd = line.strip()
            if cmd:
                self._queue.put(cmd)

    def get_command(self) -> str | None:
        """Retorna o próximo comando ou None se a fila estiver vazia."""
        try:
            return self._queue.get_nowait()
        except Exception:
            return None


# ════════════════════════════════════════════════════════════════════════════
# LOOP PRINCIPAL
# ════════════════════════════════════════════════════════════════════════════
def main():
    args = _parse_args()

    # Caminho absoluto da pasta de capturas
    save_dir = os.path.join(_HERE, args.save_dir)

    # ── Colorizer ─────────────────────────────────────────────────────────────
    colorizer = Colorizer(
        mode=args.color,
        cmap=args.cmap,
        dmin=args.dmin,
        dmax=args.dmax,
        plow=args.plow,
        phigh=args.phigh,
    )

    print('=' * 60, flush=True)
    print('  VLP-16 Open3D Visualizer', flush=True)
    if args.demo:
        print('  MODO: DEMO (pontos sintéticos — sem sensor)', flush=True)
    else:
        print(f'  MODO: Sensor real  {args.host}:{args.port}', flush=True)
    print(f'  Cor: {args.color}  |  cmap: {args.cmap}', flush=True)
    print(f'  Capturas em: {save_dir}', flush=True)
    print('=' * 60, flush=True)

    # ── Acumulador ───────────────────────────────────────────────────────────
    accumulator = PointAccumulator(max_points=args.max_points)

    # ── Thread de dados ───────────────────────────────────────────────────────
    if args.demo:
        data_thread = DemoThread(accumulator)
    else:
        data_thread = CaptureThread(args.host, args.port, accumulator)

    data_thread.start()

    # ── Leitor de comandos stdin ──────────────────────────────────────────────
    cmd_reader = StdinCommandReader()
    cmd_reader.start()

    # ── Janela Open3D ─────────────────────────────────────────────────────────
    vis = o3d.visualization.Visualizer()
    vis.create_window(
        window_name='VLP-16 — Nuvem de Pontos em Tempo Real',
        width=1280,
        height=720,
    )

    ropt = vis.get_render_option()
    ropt.background_color = np.array([0.01, 0.01, 0.02])
    ropt.point_size       = 1.5

    pcd  = o3d.geometry.PointCloud()
    vis.add_geometry(pcd)

    axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=1.0)
    vis.add_geometry(axes)

    # ── Sinal de parada ───────────────────────────────────────────────────────
    _stop = threading.Event()

    def _on_signal(signum, frame):
        print(f'\n[visualizer] Sinal {signum} — encerrando.', flush=True)
        _stop.set()

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT,  _on_signal)

    print('[visualizer] Janela aberta. Aguardando dados …', flush=True)
    print('[visualizer] Comandos: save_pcd, save_ply, save_csv, screenshot, '
          'record_start, record_stop, clear, stats', flush=True)

    # ── Estado de controle ────────────────────────────────────────────────────
    UPDATE_INTERVAL  = 0.08   # ~12 FPS de atualização da nuvem
    METRICS_INTERVAL = 1.0    # publicar métricas a cada 1 s
    _last_update     = 0.0
    _last_metrics    = 0.0
    _last_total      = -1
    _first_frame     = True
    _current_data    = None   # último array (N,4) renderizado
    _recording       = False
    _record_thread: RecordThread | None = None
    _last_saved: str | None  = None

    # ── Loop de renderização ──────────────────────────────────────────────────
    while not _stop.is_set():
        now = time.time()

        # ── Atualiza nuvem de pontos ─────────────────────────────────────────
        if now - _last_update >= UPDATE_INTERVAL:
            _last_update  = now
            current_total = accumulator.total_pts

            if current_total != _last_total:
                _last_total  = current_total
                data = accumulator.get_xyzrgbi()

                if data is not None and len(data) > 0:
                    _current_data = data
                    xyz_show, colors = colorizer.colorize(data)
                    if len(xyz_show) > 0:
                        pcd.points = o3d.utility.Vector3dVector(xyz_show)
                        pcd.colors = o3d.utility.Vector3dVector(colors)
                        vis.update_geometry(pcd)

                    if _first_frame:
                        vis.reset_view_point(True)
                        _first_frame = False

        # ── Publica métricas periodicamente ──────────────────────────────────
        if now - _last_metrics >= METRICS_INTERVAL:
            _last_metrics = now
            m = _compute_metrics(
                acc=accumulator,
                data=_current_data,
                recording=_recording,
                saved=_last_saved,
            )
            _publish_metrics(m)
            _last_saved = None   # limpa flag de "salvo recentemente"

        # ── Processa comandos do notebook ─────────────────────────────────────
        cmd = cmd_reader.get_command()
        if cmd:
            print(f'[cmd] Recebido: {cmd}', flush=True)
            _last_saved = None

            if cmd == 'save_pcd':
                _last_saved = save_pointcloud(_current_data, save_dir, 'pcd')

            elif cmd == 'save_ply':
                _last_saved = save_pointcloud(_current_data, save_dir, 'ply')

            elif cmd == 'save_csv':
                _last_saved = save_pointcloud(_current_data, save_dir, 'csv')

            elif cmd == 'screenshot':
                _last_saved = save_screenshot(vis, save_dir)

            elif cmd == 'record_start':
                if not _recording:
                    _record_thread = RecordThread(accumulator, save_dir)
                    _record_thread.start()
                    _recording = True
                    print('[cmd] Gravação iniciada.', flush=True)
                else:
                    print('[cmd] Gravação já em andamento.', flush=True)

            elif cmd == 'record_stop':
                if _recording and _record_thread is not None:
                    _record_thread.stop()
                    _recording = False
                    print('[cmd] Gravação encerrada.', flush=True)
                else:
                    print('[cmd] Nenhuma gravação em andamento.', flush=True)

            elif cmd == 'clear':
                accumulator.clear()
                _current_data = None
                _last_total   = -1
                print('[cmd] Buffer limpo.', flush=True)

            elif cmd == 'stats':
                m = _compute_metrics(accumulator, _current_data,
                                     _recording, _last_saved)
                _publish_metrics(m)

            else:
                print(f'[cmd] Comando desconhecido: {cmd!r}', flush=True)

        # poll_events() retorna False ao fechar a janela
        if not vis.poll_events():
            _stop.set()
            break
        vis.update_renderer()

    # ── Encerramento ──────────────────────────────────────────────────────────
    print('\n[visualizer] Encerrando …', flush=True)
    if _recording and _record_thread is not None:
        _record_thread.stop()
    data_thread.stop()
    vis.destroy_window()
    print('[visualizer] Encerrado.', flush=True)


if __name__ == '__main__':
    main()
