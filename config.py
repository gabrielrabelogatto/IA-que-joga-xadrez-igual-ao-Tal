"""Configurações centrais do projeto Xadrez IA Beta v1 (Cérebro em Branco)."""
import os
import torch

# Diretórios de dados
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MEMORIA_DIR = os.path.join(BASE_DIR, "memoria")
MODELOS_DIR = os.path.join(BASE_DIR, "modelos")

CONHECIMENTO_PATH = os.path.join(MEMORIA_DIR, "conhecimento.json")
HISTORICO_TESTES_PATH = os.path.join(MEMORIA_DIR, "historico_testes.json")
MODELO_PATH = os.path.join(MODELOS_DIR, "cerebro_v1.pth")

# Configuração do Ollama local
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
OLLAMA_TIMEOUT = 120

# Hardware (usa GPU CUDA automaticamente se disponível)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Aceleração de treino: 1 "hora simulada" de exercícios = N episódios/desafios rápidos
EPISODIOS_POR_HORA_SIMULADA = 40
PASSOS_MAX_POR_PARTIDA = 80
LEARNING_RATE = 1e-3

# Cabeçalho padrão para requisições web/Lichess
USER_AGENT = "XadrezIABeta/1.0 (Local Chess Trainer)"
