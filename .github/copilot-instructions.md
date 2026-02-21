# 🚀 Projeto: Sistema de Mapeamento Rodoviário com LiDAR e Visão Computacional

## 🧠 Contexto do Projeto

Este projeto está sendo desenvolvido em ambiente Linux (Ubuntu) e será executado em um notebook embarcado dentro de um veículo.

Configuração atual do sistema:

- GPU NVIDIA com CUDA ativo
- PyTorch com suporte CUDA funcionando
- Ambiente virtual Python configurado
- Processamento voltado para visão computacional e nuvem de pontos

O objetivo é construir um sistema de mapeamento rodoviário automatizado utilizando LiDAR e câmera.

---

## 📡 Integração Atual – Velodyne VLP-16

Sensor em uso:

- **Modelo:** Velodyne VLP-16
- **Conexão:** Ethernet (UDP)
- **IP do sensor:** `192.168.1.201`
- **IP da máquina (host):** `192.168.1.100`
- **Data Port:** `2368`
- **Telemetry Port:** `8308`

O sensor já está funcionando e transmitindo pacotes corretamente.

---

## 🎯 Objetivo da Fase Atual

Desenvolver uma aplicação em Python capaz de:

- Capturar os dados UDP do VLP-16
- Processar os dados da nuvem de pontos
- Criar visualização 3D em tempo real
- Salvar dados para processamento posterior
- Estruturar o projeto para futura integração com câmera e GPS

Nesta fase, os testes estão sendo realizados em ambiente interno.

---

## 🚗 Objetivo Final do Projeto

Implementar o sistema completo em um veículo para realizar mapeamento rodoviário automatizado.

O sistema deverá ser capaz de:

- Detectar buracos
- Detectar trincas
- Detectar placas de sinalização
- Detectar árvores e obstáculos
- Gerar mapa 3D da via
- Integrar dados LiDAR + câmera
- Utilizar YOLO para classificação de defeitos
- Salvar imagem + coordenada + métricas geométricas
- Armazenar dados georreferenciados em banco estruturado

---

## 🏗 Arquitetura Esperada

O projeto deve ser estruturado de forma modular, com separação clara entre:

### Aquisição
- LiDAR
- Câmera
- GPS
- IMU (futuro)

### Processamento
- Decodificação de pacotes LiDAR
- Construção da nuvem de pontos
- Segmentação do solo
- Fusão LiDAR + imagem
- Detecção com modelos de IA

### Persistência
- Armazenamento de dados brutos
- Armazenamento de eventos detectados
- Estrutura preparada para banco de dados

### Visualização
- Interface para visualização 3D
- Painel de monitoramento em tempo real

---

## 📌 Diretrizes para Geração de Código

- Priorizar código modular
- Separar captura, processamento e visualização
- Preparar estrutura escalável
- Evitar código monolítico
- Implementar logs estruturados
- Garantir compatibilidade com execução contínua em veículo
- Preparar base para futura integração com ROS2, se necessário

---

## 📈 Direção Estratégica

O projeto deve evoluir para um sistema robusto de inspeção rodoviária automatizada, combinando:

- Geometria 3D (LiDAR)
- Visão computacional (câmera)
- Inteligência artificial
- Georreferenciamento

O foco é construir uma base sólida e escalável desde o início.

# Início
Por enquanto vamos focar no velodyne, quero construir passo a passo, se possivel usando a biblioteca jupter para ir vendo as interacoes. quero que tudo seja feito organizado em suas devidas pastas em src/veloyne.

1 - arquivos devem ter sempre comentário.
2 - toda biblioteca deverá ser instalada no venv e no arquivo .txt