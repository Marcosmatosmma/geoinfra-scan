"""
decoder.py — Decodificador de pacotes do Velodyne VLP-16.

Converte o payload binário de 1206 bytes em arrays NumPy com as coordenadas
XYZ e a intensidade de cada ponto.

Estrutura de um pacote VLP-16 (1206 bytes):
  12 blocos × 100 bytes = 1200 bytes de dados
  + 4 bytes de timestamp
  + 2 bytes de fábrica (modelo/modo)

Cada bloco (100 bytes):
  2 bytes  — flag (0xFF 0xEE)
  2 bytes  — azimute (× 0,01° → graus)
  32 canais × 3 bytes = 96 bytes
    └─ cada canal: 2 bytes distância (× 0,002 m) + 1 byte intensidade
    └─ 16 canais na 1ª disparada + 16 canais na 2ª disparada (interleaved)

Referência: Velodyne VLP-16 User Manual, seção "Packet Structure".
"""

import struct
import numpy as np
from typing import Optional

# ── Ângulos verticais fixos por laser ID (graus) ──────────────────────────────
# Ordem definida pelo firmware do VLP-16 (par = negativo, ímpar = positivo)
VERTICAL_ANGLES_DEG = np.array(
    [-15, 1, -13, 3, -11, 5, -9, 7, -7, 9, -5, 11, -3, 13, -1, 15],
    dtype=np.float32,
)
VERTICAL_ANGLES_RAD = np.deg2rad(VERTICAL_ANGLES_DEG)

# ── Constantes do protocolo ───────────────────────────────────────────────────
BLOCK_FLAG          = 0xEEFF       # flag little-endian nos 2 primeiros bytes
NUM_BLOCKS          = 12           # blocos por pacote
NUM_LASERS          = 16           # lasers por disparada
BLOCK_SIZE          = 100          # bytes por bloco
DISTANCE_RESOLUTION = 0.002        # metros por unidade (2 mm)
AZIMUTH_RESOLUTION  = 0.01         # graus por unidade

# Intervalo de tempo entre disparadas consecutivas dentro de um bloco (µs)
# VLP-16: ciclo de 55,296 µs por bloco, duas disparadas → ≈ 27,648 µs cada
FIRING_SEQ_OFFSET_US = 55.296 / 2   # ~27.648 µs


def decode_packet(data: bytes) -> Optional[np.ndarray]:
    """
    Decodifica um pacote bruto VLP-16 e retorna uma nuvem de pontos.

    Args:
        data: payload UDP de 1206 bytes.

    Returns:
        Array NumPy de forma (N, 4) com colunas [x, y, z, intensity],
        ou None se o pacote for inválido.
    """
    if len(data) != 1206:
        return None

    points = []

    # Processa os 12 blocos do pacote
    for block_idx in range(NUM_BLOCKS):
        offset = block_idx * BLOCK_SIZE

        # Lê flag e azimute
        flag    = struct.unpack_from("<H", data, offset)[0]
        azimuth = struct.unpack_from("<H", data, offset + 2)[0] * AZIMUTH_RESOLUTION

        if flag != BLOCK_FLAG:
            continue  # Bloco inválido — ignora

        # Estima azimute para a 2ª disparada por interpolação (quando disponível)
        if block_idx < NUM_BLOCKS - 1:
            next_az_raw = struct.unpack_from("<H", data, (block_idx + 1) * BLOCK_SIZE + 2)[0]
            next_az = next_az_raw * AZIMUTH_RESOLUTION
            # Trata cruzamento de 360° → 0°
            delta = next_az - azimuth
            if delta < 0:
                delta += 360.0
            az_second = (azimuth + delta / 2.0) % 360.0
        else:
            az_second = azimuth

        # Processa as duas disparadas (0–15 = 1ª, 16–31 = 2ª)
        for firing in range(2):
            az_used = azimuth if firing == 0 else az_second
            az_rad  = np.deg2rad(az_used)

            for laser_id in range(NUM_LASERS):
                # Posição do canal dentro do bloco
                channel_offset = offset + 4 + (firing * NUM_LASERS + laser_id) * 3

                raw_dist  = struct.unpack_from("<H", data, channel_offset)[0]
                intensity = data[channel_offset + 2]

                distance = raw_dist * DISTANCE_RESOLUTION  # metros

                # Pontos com distância zero são inválidos (sem retorno)
                if distance == 0.0:
                    continue

                elev_rad = VERTICAL_ANGLES_RAD[laser_id]

                # Conversão de coordenadas esféricas → cartesianas
                r_xy = distance * np.cos(elev_rad)
                x    = r_xy * np.sin(az_rad)
                y    = r_xy * np.cos(az_rad)
                z    = distance * np.sin(elev_rad)

                points.append((x, y, z, float(intensity)))

    if not points:
        return None

    return np.array(points, dtype=np.float32)


def decode_packet_fast(data: bytes) -> Optional[np.ndarray]:
    """
    Versão vetorizada (NumPy) do decodificador — mais eficiente para uso
    contínuo em tempo real.

    Returns:
        Array NumPy de forma (N, 4): [x, y, z, intensity], ou None.
    """
    if len(data) != 1206:
        return None

    # ── Lê azimutes e canais de todos os blocos de uma vez ────────────────────
    # Formato: H = unsigned short (little-endian)
    blocks_data = np.frombuffer(data[:1200], dtype=np.uint8).reshape(NUM_BLOCKS, BLOCK_SIZE)

    # Flags (bytes 0-1 de cada bloco, little-endian)
    flags = blocks_data[:, 0].astype(np.uint16) | (blocks_data[:, 1].astype(np.uint16) << 8)
    valid_blocks = (flags == BLOCK_FLAG)

    # Azimutes (bytes 2-3) — bitwise OR exige inteiro; só converte para float no final
    az_raw   = (blocks_data[:, 2].astype(np.uint16) | (blocks_data[:, 3].astype(np.uint16) << 8))
    azimuths = az_raw.astype(np.float32) * AZIMUTH_RESOLUTION  # graus

    # Interpola azimute da 2ª disparada
    az_second = np.empty_like(azimuths)
    az_second[:-1] = azimuths[:-1] + (np.mod(azimuths[1:] - azimuths[:-1], 360.0) / 2.0)
    az_second[-1]  = azimuths[-1]

    all_points = []

    for block_idx in range(NUM_BLOCKS):
        if not valid_blocks[block_idx]:
            continue

        for firing in range(2):
            az_deg = azimuths[block_idx] if firing == 0 else az_second[block_idx]
            az_rad = np.deg2rad(az_deg)

            base = 4 + firing * NUM_LASERS * 3
            channels = blocks_data[block_idx, base : base + NUM_LASERS * 3].reshape(NUM_LASERS, 3)

            raw_dist  = (channels[:, 0].astype(np.uint32) | (channels[:, 1].astype(np.uint32) << 8))
            intensity = channels[:, 2].astype(np.float32)
            distances = raw_dist.astype(np.float32) * DISTANCE_RESOLUTION

            mask = distances > 0.0
            if not mask.any():
                continue

            d   = distances[mask]
            elv = VERTICAL_ANGLES_RAD[mask]
            itn = intensity[mask]

            r_xy = d * np.cos(elv)
            x    = r_xy * np.sin(az_rad)
            y    = r_xy * np.cos(az_rad)
            z    = d * np.sin(elv)

            all_points.append(np.column_stack([x, y, z, itn]))

    if not all_points:
        return None

    return np.vstack(all_points).astype(np.float32)


def get_timestamp_us(data: bytes) -> int:
    """
    Extrai o timestamp do pacote (microsegundos desde a última hora cheia).

    Returns:
        Timestamp em microssegundos (uint32).
    """
    return struct.unpack_from("<I", data, 1200)[0]
