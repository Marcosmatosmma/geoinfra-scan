"""
capture.py — Módulo de captura UDP do sensor Velodyne VLP-16.

Responsável por:
- Abrir socket UDP na porta 2368
- Receber pacotes brutos do VLP-16 em uma thread separada
- Disponibilizar os pacotes em uma fila thread-safe para processamento posterior

Configuração de rede:
  IP do sensor : 192.168.1.201
  IP da máquina: 192.168.1.100
  Data Port    : 2368
"""

import socket
import threading
import queue
import logging
from typing import Optional

# ── Logging estruturado ───────────────────────────────────────────────────────
logger = logging.getLogger(__name__)

# ── Constantes do protocolo ───────────────────────────────────────────────────
VELODYNE_DATA_PORT     = 2368      # Porta padrão de dados do VLP-16
VELODYNE_IP            = "192.168.1.201"
HOST_IP                = "192.168.1.100"
PACKET_SIZE            = 1206      # Tamanho fixo de cada pacote VLP-16 (bytes)
QUEUE_MAX_SIZE         = 256       # Tamanho máximo da fila de pacotes


class VelodyneCapture:
    """
    Captura pacotes UDP do VLP-16 em background.

    Uso básico:
        cap = VelodyneCapture()
        cap.start()
        packet = cap.get_packet()   # retorna bytes ou None (timeout)
        cap.stop()
    """

    def __init__(
        self,
        host: str = HOST_IP,
        port: int = VELODYNE_DATA_PORT,
        queue_size: int = QUEUE_MAX_SIZE,
    ) -> None:
        self.host       = host
        self.port       = port
        self._queue: queue.Queue[bytes] = queue.Queue(maxsize=queue_size)
        self._socket: Optional[socket.socket] = None
        self._thread: Optional[threading.Thread] = None
        self._running   = threading.Event()

        # Estatísticas acessíveis externamente
        self.packets_received = 0
        self.packets_dropped  = 0   # descartados quando a fila está cheia

    # ── Ciclo de vida ─────────────────────────────────────────────────────────

    def start(self) -> None:
        """Abre o socket e inicia a thread de captura."""
        if self._running.is_set():
            logger.warning("Captura já está em execução.")
            return

        self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        # SO_REUSEPORT (Linux ≥3.9) — permite múltiplos processos/threads bindarem a
        # mesma porta UDP sem erro, útil quando dashboard e fusão rodam em paralelo.
        try:
            self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
        except AttributeError:
            pass   # Windows não tem SO_REUSEPORT
        # Timeout para que a thread possa verificar o flag de parada
        self._socket.settimeout(1.0)
        self._socket.bind((self.host, self.port))

        self._running.set()
        self._thread = threading.Thread(
            target=self._capture_loop,
            name="velodyne-capture",
            daemon=True,
        )
        self._thread.start()
        logger.info("Captura iniciada em %s:%d", self.host, self.port)

    def stop(self) -> None:
        """Sinaliza parada e aguarda a thread terminar."""
        self._running.clear()
        if self._thread:
            self._thread.join(timeout=3.0)
        if self._socket:
            self._socket.close()
            self._socket = None
        logger.info(
            "Captura encerrada. Pacotes recebidos: %d | descartados: %d",
            self.packets_received,
            self.packets_dropped,
        )

    # ── Loop interno de captura ───────────────────────────────────────────────

    def _capture_loop(self) -> None:
        """Thread interna: recebe pacotes e os coloca na fila."""
        while self._running.is_set():
            try:
                data, _ = self._socket.recvfrom(PACKET_SIZE)
            except socket.timeout:
                # Timeout normal — verifica se deve parar
                continue
            except OSError:
                # Socket fechado externamente (chamada a stop())
                break

            self.packets_received += 1

            try:
                self._queue.put_nowait(data)
            except queue.Full:
                # Remove o pacote mais antigo para não travar
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    pass
                self._queue.put_nowait(data)
                self.packets_dropped += 1

    # ── Interface pública ─────────────────────────────────────────────────────

    def get_packet(self, timeout: float = 0.1) -> Optional[bytes]:
        """
        Retorna o próximo pacote disponível.

        Args:
            timeout: segundos de espera máxima.

        Returns:
            bytes com o payload do pacote, ou None se não houver dado no prazo.
        """
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def queue_size(self) -> int:
        """Retorna a quantidade atual de pacotes na fila."""
        return self._queue.qsize()

    @property
    def is_running(self) -> bool:
        """True se a captura estiver ativa."""
        return self._running.is_set()
