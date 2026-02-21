"""
view_pcd.py — Visualizador de arquivos PCD/PLY com múltiplos modos de cor.

Uso:
    python view_pcd.py arquivo.pcd [--color z|dist|intensity] [--dmin 1.0] [--dmax 40.0]

Argumentos:
    arquivo         Caminho para o arquivo .pcd ou .ply
    --color         Modo de colorização:
                        z         → colorir por altura (padrão)
                        dist      → colorir por distância euclidiana ao sensor
                        intensity → colorir por intensidade de retorno (se disponível)
    --dmin          Distância mínima a exibir em metros  (padrão: 0.1, só para modo dist)
    --dmax          Distância máxima a exibir em metros  (padrão: 40.0, só para modo dist)
    --cmap          Colormap matplotlib a usar           (padrão: turbo)
    --plow          Percentil inferior para normalização (padrão: 2)
    --phigh         Percentil superior para normalização (padrão: 98)
"""

import argparse
import os
import sys

import matplotlib.cm as cm
import numpy as np
import open3d as o3d


# ════════════════════════════════════════════════════════════════════════════
# ARGUMENTOS
# ════════════════════════════════════════════════════════════════════════════
def _parse_args():
    p = argparse.ArgumentParser(description='Visualizador PCD/PLY com colormap')
    p.add_argument('file',            help='Arquivo .pcd ou .ply')
    p.add_argument('--color',  default='dist',
                   choices=['z', 'dist', 'intensity'],
                   help='Modo de colorização (padrão: dist)')
    p.add_argument('--dmin',   default=0.1,  type=float,
                   help='Distância mínima a manter (m), modo dist (padrão: 0.1)')
    p.add_argument('--dmax',   default=40.0, type=float,
                   help='Distância máxima a manter (m), modo dist (padrão: 40.0)')
    p.add_argument('--cmap',   default='turbo',
                   help='Colormap matplotlib (padrão: turbo)')
    p.add_argument('--plow',   default=2,    type=float,
                   help='Percentil inferior para normalização (padrão: 2)')
    p.add_argument('--phigh',  default=98,   type=float,
                   help='Percentil superior para normalização (padrão: 98)')
    return p.parse_args()


# ════════════════════════════════════════════════════════════════════════════
# LUT — lookup table de colormap (rápido, sem importe de matplotlib no loop)
# ════════════════════════════════════════════════════════════════════════════
def _build_lut(cmap_name: str, n: int = 256) -> np.ndarray:
    """Pré-computa tabela RGB (n, 3) para o colormap solicitado."""
    try:
        lut = cm.get_cmap(cmap_name)(np.linspace(0, 1, n))[:, :3]
    except ValueError:
        print(f'[view] Colormap "{cmap_name}" não encontrado, usando turbo.', flush=True)
        lut = cm.turbo(np.linspace(0, 1, n))[:, :3]
    return lut.astype(np.float64)


# ════════════════════════════════════════════════════════════════════════════
# NORMALIZAÇÃO ROBUSTA (percentis para evitar outliers)
# ════════════════════════════════════════════════════════════════════════════
def _normalize_percentile(values: np.ndarray, plow: float, phigh: float) -> np.ndarray:
    """
    Normaliza array para [0, 1] usando percentis para robustez a outliers.

    Parâmetros
    ----------
    values : array 1D
    plow   : percentil inferior (ex: 2  → corta os 2% menores valores)
    phigh  : percentil superior (ex: 98 → corta os 2% maiores valores)
    """
    v_low  = np.percentile(values, plow)
    v_high = np.percentile(values, phigh)
    span   = v_high - v_low

    if span < 1e-9:
        # Todos os valores são iguais — retorna meio-tom
        return np.full(len(values), 0.5, dtype=np.float64)

    t = np.clip((values - v_low) / span, 0.0, 1.0)
    print(f'[view] Normalização: [{v_low:.3f} → {v_high:.3f}]  (p{plow:.0f}–p{phigh:.0f})',
          flush=True)
    return t


# ════════════════════════════════════════════════════════════════════════════
# COLORIZAÇÃO
# ════════════════════════════════════════════════════════════════════════════
def _colorize_by_distance(
    pts: np.ndarray,
    lut: np.ndarray,
    plow: float,
    phigh: float,
    dmin: float,
    dmax: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Colore a nuvem por distância euclidiana ao sensor (origem).

    1. Calcula d = sqrt(x² + y² + z²) para cada ponto.
    2. Filtra pontos com dmin <= d <= dmax (remove ruído próximo e outliers distantes).
    3. Normaliza d filtrado usando percentis plow e phigh.
    4. Mapeia para RGB via LUT.

    Retorna
    -------
    pts_filt   : (M, 3) — pontos filtrados
    colors     : (M, 3) — cores RGB em [0, 1]
    """
    # Calcula distância de cada ponto à origem (posição do sensor)
    dist = np.linalg.norm(pts, axis=1)   # (N,)

    # Filtro por distância mínima e máxima
    mask = (dist >= dmin) & (dist <= dmax)
    n_before = len(pts)
    pts_f    = pts[mask]
    dist_f   = dist[mask]
    n_after  = len(pts_f)

    print(f'[view] Filtro distância [{dmin:.1f}m, {dmax:.1f}m]: '
          f'{n_before:,} → {n_after:,} pontos ({n_before - n_after:,} removidos)',
          flush=True)

    if n_after == 0:
        print('[view] AVISO: nenhum ponto restou após o filtro. Ajuste --dmin/--dmax.',
              flush=True)
        return pts_f, np.zeros((0, 3))

    # Normaliza com percentis (robusto a outliers)
    t   = _normalize_percentile(dist_f, plow, phigh)
    idx = (t * (len(lut) - 1)).astype(np.int32)
    return pts_f, lut[idx]


def _colorize_by_z(
    pts: np.ndarray,
    lut: np.ndarray,
    plow: float,
    phigh: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Colore por altura Z com normalização por percentis."""
    t   = _normalize_percentile(pts[:, 2], plow, phigh)
    idx = (t * (len(lut) - 1)).astype(np.int32)
    return pts, lut[idx]


def _colorize_by_intensity(
    pts: np.ndarray,
    intensities: np.ndarray | None,
    lut: np.ndarray,
    plow: float,
    phigh: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Colore por intensidade de retorno.
    Se o arquivo não tiver campo de intensidade, usa distância como fallback.
    """
    if intensities is None or len(intensities) == 0:
        print('[view] Intensidade não disponível no arquivo — usando distância como fallback.',
              flush=True)
        dist = np.linalg.norm(pts, axis=1)
        t    = _normalize_percentile(dist, plow, phigh)
    else:
        t = _normalize_percentile(intensities, plow, phigh)

    idx = (t * (len(lut) - 1)).astype(np.int32)
    return pts, lut[idx]


# ════════════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════════════
def main():
    args = _parse_args()

    # ── Carrega nuvem ─────────────────────────────────────────────────────────
    if not os.path.isfile(args.file):
        print(f'[view] ERRO: arquivo não encontrado: {args.file}', flush=True)
        sys.exit(1)

    pcd = o3d.io.read_point_cloud(args.file)
    pts = np.asarray(pcd.points)

    if len(pts) == 0:
        print('[view] ERRO: arquivo sem pontos.', flush=True)
        sys.exit(1)

    # Intensidades (campo escalar opcional nos arquivos PCD)
    intensities: np.ndarray | None = None
    if pcd.has_colors():
        # Alguns exportadores salvam intensidade no canal R do RGB
        intensities = np.asarray(pcd.colors)[:, 0]

    print('=' * 55, flush=True)
    print(f'  Arquivo  : {os.path.basename(args.file)}', flush=True)
    print(f'  Pontos   : {len(pts):,}', flush=True)
    print(f'  Modo cor : {args.color}', flush=True)
    print(f'  Colormap : {args.cmap}', flush=True)
    print('=' * 55, flush=True)

    # ── Calcula estatísticas gerais ───────────────────────────────────────────
    dist_all = np.linalg.norm(pts, axis=1)
    print(f'[view] Distâncias — min: {dist_all.min():.2f} m  '
          f'max: {dist_all.max():.2f} m  '
          f'média: {dist_all.mean():.2f} m', flush=True)

    bb_min = pts.min(axis=0)
    bb_max = pts.max(axis=0)
    ext    = bb_max - bb_min
    print(f'[view] BBox — L(X)={ext[0]:.2f} m  P(Y)={ext[1]:.2f} m  A(Z)={ext[2]:.2f} m',
          flush=True)

    # ── Constrói LUT ─────────────────────────────────────────────────────────
    lut = _build_lut(args.cmap)

    # ── Coloriza conforme modo ────────────────────────────────────────────────
    if args.color == 'dist':
        pts_show, colors = _colorize_by_distance(
            pts, lut, args.plow, args.phigh, args.dmin, args.dmax,
        )
    elif args.color == 'z':
        pts_show, colors = _colorize_by_z(pts, lut, args.plow, args.phigh)
    else:  # intensity
        pts_show, colors = _colorize_by_intensity(
            pts, intensities, lut, args.plow, args.phigh,
        )

    if len(pts_show) == 0:
        print('[view] Nenhum ponto para exibir.', flush=True)
        sys.exit(1)

    # ── Monta objeto Open3D ───────────────────────────────────────────────────
    pcd_show = o3d.geometry.PointCloud()
    pcd_show.points = o3d.utility.Vector3dVector(pts_show)
    pcd_show.colors = o3d.utility.Vector3dVector(colors)

    # Bounding box Open3D (azul)
    bb_o3d = pcd_show.get_axis_aligned_bounding_box()
    bb_o3d.color = (0.3, 0.3, 1.0)

    # Eixos de referência (1 m)
    axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=1.0)

    mode_label = {
        'dist':      'Distância ao Sensor',
        'z':         'Altura (Z)',
        'intensity': 'Intensidade',
    }[args.color]

    title = (
        f'{os.path.basename(args.file)}  —  '
        f'{len(pts_show):,} pts  |  cor: {mode_label}  |  cmap: {args.cmap}'
    )

    print(f'[view] Abrindo janela Open3D: "{title}"', flush=True)
    print('[view] Controles: botão direito = rotacionar | scroll = zoom | '
          'Ctrl+C = copiar câmera | Q = fechar', flush=True)

    # ── Abre janela Open3D ────────────────────────────────────────────────────
    o3d.visualization.draw_geometries(
        [pcd_show, bb_o3d, axes],
        window_name=title,
        width=1280,
        height=720,
    )

    print('[view] Janela fechada.', flush=True)


if __name__ == '__main__':
    main()
