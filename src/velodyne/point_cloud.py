"""
point_cloud.py — Buffer circular da nuvem de pontos do VLP-16.

Gerencia o acúmulo de pontos de múltiplos pacotes, representando uma
ou mais varreduras completas (rotações de 360°).

Responsabilidades:
- Receber arrays de pontos decodificados
- Manter um buffer com tamanho máximo configurável
- Calcular estatísticas básicas (distâncias, contagem, etc.)
- Fornecer cópia thread-safe para a camada de visualização
"""

import threading
import numpy as np
from typing import Optional, Dict, Any


class PointCloudBuffer:
    """
    Buffer circular thread-safe para acúmulo de pontos 3D.

    Cada ponto é representado como [x, y, z, intensity] (float32).
    """

    def __init__(self, max_points: int = 30_000) -> None:
        """
        Args:
            max_points: número máximo de pontos mantidos no buffer.
                        O VLP-16 gera ~28 800 pontos/s a 10 Hz.
        """
        self.max_points = max_points
        self._lock      = threading.Lock()

        # Buffer pré-alocado para evitar realocações frequentes
        self._buffer: np.ndarray = np.empty((max_points, 4), dtype=np.float32)
        self._count   = 0          # pontos válidos atualmente no buffer

        # Contadores de telemetria
        self.total_points_added = 0
        self.total_packets      = 0

    # ── Inserção ──────────────────────────────────────────────────────────────

    def add_points(self, points: np.ndarray) -> None:
        """
        Adiciona pontos ao buffer.

        Se o buffer encher, os pontos mais antigos são descartados (FIFO).

        Args:
            points: array (N, 4) com colunas [x, y, z, intensity].
        """
        if points is None or len(points) == 0:
            return

        n = len(points)

        with self._lock:
            self.total_points_added += n
            self.total_packets      += 1

            if n >= self.max_points:
                # Caso extremo: mais pontos do que o buffer suporta
                self._buffer[:] = points[-self.max_points:]
                self._count     = self.max_points
                return

            space = self.max_points - self._count

            if n <= space:
                # Há espaço — insere diretamente
                self._buffer[self._count : self._count + n] = points
                self._count += n
            else:
                # Sem espaço — desloca buffer e insere no final
                keep = self.max_points - n
                self._buffer[:keep] = self._buffer[self._count - keep : self._count]
                self._buffer[keep:] = points
                self._count         = self.max_points

    def clear(self) -> None:
        """Limpa o buffer mantendo a memória alocada."""
        with self._lock:
            self._count = 0

    # ── Leitura ───────────────────────────────────────────────────────────────

    def get_points(self) -> np.ndarray:
        """
        Retorna uma cópia dos pontos atuais no buffer.

        Returns:
            Array (N, 4) [x, y, z, intensity] — cópia segura para thread externa.
        """
        with self._lock:
            return self._buffer[:self._count].copy()

    def get_stats(self) -> Dict[str, Any]:
        """
        Calcula estatísticas da nuvem atual.

        Returns:
            Dicionário com: n_points, dist_min, dist_max, dist_mean,
            dist_std, intensity_mean, z_min, z_max.
        """
        with self._lock:
            pts = self._buffer[:self._count]
            if len(pts) == 0:
                return {"n_points": 0}

            x, y, z, itn = pts[:, 0], pts[:, 1], pts[:, 2], pts[:, 3]
            dist = np.sqrt(x**2 + y**2 + z**2)

            return {
                "n_points"      : int(len(pts)),
                "dist_min"      : float(dist.min()),
                "dist_max"      : float(dist.max()),
                "dist_mean"     : float(dist.mean()),
                "dist_std"      : float(dist.std()),
                "intensity_mean": float(itn.mean()),
                "z_min"         : float(z.min()),
                "z_max"         : float(z.max()),
                "total_packets" : self.total_packets,
            }

    @property
    def count(self) -> int:
        """Número de pontos válidos no buffer."""
        with self._lock:
            return self._count
