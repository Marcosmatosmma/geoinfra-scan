"""
camera_stream.py — Captura de vídeo via stream MJPEG/HTTP

Conecta ao stream de câmera servido pelo Raspberry Pi 5 via Flask.

URL padrão: http://192.168.1.202:5000/api/stream

Protocolo esperado: MJPEG multipart
  Content-Type: multipart/x-mixed-replace; boundary=<frame>
  Cada parte contém um frame JPEG com cabeçalho Content-Length.

Uso básico:
    cam = CameraCapture()
    cam.start()

    frame = cam.get_frame()  # numpy array (H, W, 3) BGR ou None
    jpeg  = cam.get_jpeg()   # bytes JPEG brutos ou None

    cam.stop()

Autor: GeoInfra 360
"""

import threading
import time
import logging

import cv2
import numpy as np
import requests

log = logging.getLogger(__name__)


# ════════════════════════════════════════════════════════════════════════════
# CONFIGURAÇÕES PADRÃO
# ════════════════════════════════════════════════════════════════════════════

DEFAULT_URL            = 'http://192.168.1.202:5000/api/stream'
DEFAULT_RECONNECT_SEC  = 3.0    # Aguarda N segundos antes de tentar reconectar
DEFAULT_TIMEOUT_SEC    = 10.0   # Timeout da requisição HTTP inicial
DEFAULT_READ_TIMEOUT   = 5.0    # Timeout de leitura de cada chunk


# ════════════════════════════════════════════════════════════════════════════
# PARSER MJPEG — extrai frames JPEG de stream multipart
# ════════════════════════════════════════════════════════════════════════════

class _MJPEGParser:
    """
    Parsing leve de stream MJPEG multipart/x-mixed-replace.

    Procura pelo marcador SOI (0xFF 0xD8) e EOI (0xFF 0xD9) do JPEG
    dentro dos chunks recebidos, tornando o parser robusto a variações
    de boundary e headers intermediários.
    """

    SOI = b'\xff\xd8'   # Start Of Image JPEG
    EOI = b'\xff\xd9'   # End Of Image JPEG

    def __init__(self):
        self._buf = b''

    def feed(self, chunk: bytes) -> list[bytes]:
        """
        Alimenta o parser com novos bytes.
        Retorna lista de frames JPEG completos encontrados.
        """
        self._buf += chunk
        frames = []

        while True:
            start = self._buf.find(self.SOI)
            if start == -1:
                # Sem início de frame — descarta buffer exceto últimos 2 bytes
                self._buf = self._buf[-2:]
                break

            end = self._buf.find(self.EOI, start + 2)
            if end == -1:
                # Frame incompleto — aguarda mais dados
                self._buf = self._buf[start:]
                break

            # Frame completo encontrado
            jpeg = self._buf[start:end + 2]
            frames.append(jpeg)
            self._buf = self._buf[end + 2:]

        return frames

    def reset(self):
        """Limpa o buffer interno (usar ao reconectar)."""
        self._buf = b''


# ════════════════════════════════════════════════════════════════════════════
# CLASSE PRINCIPAL — CameraCapture
# ════════════════════════════════════════════════════════════════════════════

class CameraCapture:
    """
    Captura contínua de frames do stream MJPEG da câmera.

    Thread-safe: get_frame() / get_jpeg() podem ser chamados de qualquer
    thread enquanto a captura roda em background.

    Parâmetros
    ----------
    url           : URL do stream MJPEG (padrão: DEFAULT_URL)
    reconnect_sec : Segundos a aguardar antes de reconectar após falha
    timeout_sec   : Timeout da conexão HTTP
    read_timeout  : Timeout de leitura de cada bloco
    """

    def __init__(
        self,
        url: str            = DEFAULT_URL,
        reconnect_sec: float = DEFAULT_RECONNECT_SEC,
        timeout_sec: float   = DEFAULT_TIMEOUT_SEC,
        read_timeout: float  = DEFAULT_READ_TIMEOUT,
    ):
        self.url           = url
        self.reconnect_sec = reconnect_sec
        self.timeout_sec   = timeout_sec
        self.read_timeout  = read_timeout

        # Estado interno
        self._lock          = threading.Lock()
        self._frame: np.ndarray | None = None   # último frame decodificado (BGR)
        self._jpeg:  bytes  | None     = None   # último JPEG bruto
        self._frame_count   = 0                 # frames recebidos desde o início
        self._fps           = 0.0               # FPS estimado (atualizado a cada segundo)
        self._error: str | None        = None   # último erro de conexão
        self._running       = threading.Event()
        self._thread: threading.Thread | None = None

        # Contadores para FPS
        self._fps_count = 0
        self._fps_ts    = time.time()

    # ── Controle ─────────────────────────────────────────────────────────────

    def start(self):
        """Inicia a thread de captura em background."""
        if self._thread is not None and self._thread.is_alive():
            log.warning('[camera] Já está rodando.')
            return
        self._running.set()
        self._thread = threading.Thread(
            target=self._run,
            name='camera-capture',
            daemon=True,
        )
        self._thread.start()
        log.info(f'[camera] Iniciando captura de {self.url}')

    def stop(self):
        """Para a thread de captura e aguarda encerramento."""
        self._running.clear()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        log.info('[camera] Captura encerrada.')

    # ── Leitura de frames ─────────────────────────────────────────────────────

    def get_frame(self) -> np.ndarray | None:
        """
        Retorna o frame mais recente como array NumPy (H, W, 3) BGR.
        Retorna None se ainda não há frames ou se a câmera está offline.
        """
        with self._lock:
            return self._frame.copy() if self._frame is not None else None

    def get_jpeg(self) -> bytes | None:
        """
        Retorna o frame mais recente como bytes JPEG brutos.
        Ideal para exibição em ipywidgets.Image.
        """
        with self._lock:
            return self._jpeg

    # ── Propriedades de estado ────────────────────────────────────────────────

    @property
    def is_running(self) -> bool:
        """True se a thread de captura está ativa."""
        return self._thread is not None and self._thread.is_alive()

    @property
    def frame_count(self) -> int:
        """Total de frames recebidos desde o último start()."""
        return self._frame_count

    @property
    def fps(self) -> float:
        """FPS estimado na janela do último segundo."""
        return self._fps

    @property
    def last_error(self) -> str | None:
        """Último erro de conexão registrado, ou None se OK."""
        return self._error

    # ── Loop interno ─────────────────────────────────────────────────────────

    def _run(self):
        """Loop principal da thread de captura (reconecta automaticamente)."""
        parser = _MJPEGParser()

        while self._running.is_set():
            try:
                self._connect_and_read(parser)
            except Exception as exc:
                msg = str(exc)
                with self._lock:
                    self._error = msg
                log.warning(f'[camera] Erro de stream: {msg}')
                log.info(f'[camera] Reconectando em {self.reconnect_sec}s…')
                parser.reset()
                # Espera antes de reconectar, mas cancela se stop() for chamado
                self._running.wait(timeout=self.reconnect_sec)

        log.info('[camera] Thread encerrada.')

    def _connect_and_read(self, parser: _MJPEGParser):
        """
        Conecta ao stream HTTP e processa frames até erro ou stop().

        Usa streaming requests (iter_content) para receber chunks
        conforme chegam, sem buffer completo em memória.
        """
        log.info(f'[camera] Conectando a {self.url}…')

        with requests.get(
            self.url,
            stream=True,
            timeout=(self.timeout_sec, self.read_timeout),
        ) as resp:
            resp.raise_for_status()

            content_type = resp.headers.get('Content-Type', '')
            log.info(f'[camera] Conectado. Content-Type: {content_type}')
            with self._lock:
                self._error = None   # conexão bem-sucedida

            # Lê chunks de 4 KB e alimenta o parser MJPEG
            for chunk in resp.iter_content(chunk_size=4096):
                if not self._running.is_set():
                    break
                if not chunk:
                    continue

                frames = parser.feed(chunk)
                for jpeg_bytes in frames:
                    self._process_jpeg(jpeg_bytes)

    def _process_jpeg(self, jpeg_bytes: bytes):
        """Decodifica um frame JPEG e armazena frame + jpeg de forma thread-safe."""
        # Decodifica para numpy array BGR
        arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            return   # frame corrompido — ignora

        now = time.time()
        with self._lock:
            self._frame       = frame
            self._jpeg        = jpeg_bytes
            self._frame_count += 1
            self._fps_count   += 1

            # Atualiza FPS a cada segundo
            dt = now - self._fps_ts
            if dt >= 1.0:
                self._fps      = self._fps_count / dt
                self._fps_count = 0
                self._fps_ts   = now
