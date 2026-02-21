"""
velodyne — Pacote de captura e decodificação do sensor Velodyne VLP-16.

Módulos:
    capture     → VelodyneCapture: captura UDP em background
    decoder     → decode_packet_fast: decodifica pacote para array NumPy
    point_cloud → PointCloudBuffer: buffer thread-safe de nuvens de pontos
"""
