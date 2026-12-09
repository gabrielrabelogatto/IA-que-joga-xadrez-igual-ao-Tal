"""Rede Neural PyTorch 100% em branco (Tabula Rasa).

A rede não possui nenhuma heurística de xadrez, nenhum valor de peça
e nenhuma regra embutida. Ela recebe apenas uma grade 8x8x13 e escolhe
um par de casas (origem -> destino) entre 4096 possibilidades.
"""
import os
from typing import Tuple

import chess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import config

PECA_PARA_CANAL = {
    (chess.PAWN, chess.WHITE): 0,
    (chess.KNIGHT, chess.WHITE): 1,
    (chess.BISHOP, chess.WHITE): 2,
    (chess.ROOK, chess.WHITE): 3,
    (chess.QUEEN, chess.WHITE): 4,
    (chess.KING, chess.WHITE): 5,
    (chess.PAWN, chess.BLACK): 6,
    (chess.KNIGHT, chess.BLACK): 7,
    (chess.BISHOP, chess.BLACK): 8,
    (chess.ROOK, chess.BLACK): 9,
    (chess.QUEEN, chess.BLACK): 10,
    (chess.KING, chess.BLACK): 11,
}


def tabuleiro_para_tensor(board: chess.Board) -> torch.Tensor:
    """Converte o estado visual do tabuleiro 8x8 em um tensor (13, 8, 8)."""
    estado = np.zeros((13, 8, 8), dtype=np.float32)
    for square, piece in board.piece_map().items():
        canal = PECA_PARA_CANAL[(piece.piece_type, piece.color)]
        linha = chess.square_rank(square)
        coluna = chess.square_file(square)
        estado[canal, linha, coluna] = 1.0
    estado[12, :, :] = 1.0 if board.turn == chess.WHITE else 0.0
    return torch.from_numpy(estado)


def lance_para_indice(move: chess.Move) -> int:
    """Mapeia (origem, destino) -> índice 0..4095."""
    return move.from_square * 64 + move.to_square


def indice_para_casas(indice: int) -> Tuple[int, int]:
    """Mapeia índice 0..4095 -> (origem, destino)."""
    return divmod(indice, 64)


class BlocoResidual(nn.Module):
    def __init__(self, canais: int):
        super().__init__()
        self.conv1 = nn.Conv2d(canais, canais, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(canais)
        self.conv2 = nn.Conv2d(canais, canais, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(canais)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + x)


class CerebroEmBranco(nn.Module):
    """Rede neural convolucional inicializada aleatoriamente (zero conhecimento)."""

    def __init__(self, canais: int = 64, blocos: int = 3):
        super().__init__()
        self.entrada = nn.Sequential(
            nn.Conv2d(13, canais, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(canais),
            nn.ReLU(),
        )
        self.torre = nn.Sequential(*[BlocoResidual(canais) for _ in range(blocos)])

        # Cabeça de Política: 4096 pares (casa_origem -> casa_destino)
        self.politica_conv = nn.Conv2d(canais, 16, kernel_size=1)
        self.politica_fc = nn.Linear(16 * 8 * 8, 4096)

        # Cabeça de Valor: estima quão boa a posição parece (-1 a +1)
        self.valor_conv = nn.Conv2d(canais, 4, kernel_size=1)
        self.valor_fc1 = nn.Linear(4 * 8 * 8, 64)
        self.valor_fc2 = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.torre(self.entrada(x))
        p = F.relu(self.politica_conv(h)).flatten(1)
        logits = self.politica_fc(p)

        v = F.relu(self.valor_conv(h)).flatten(1)
        v = F.relu(self.valor_fc1(v))
        valor = torch.tanh(self.valor_fc2(v))
        return logits, valor


def carregar_ou_criar_cerebro() -> CerebroEmBranco:
    modelo = CerebroEmBranco().to(config.DEVICE)
    if os.path.exists(config.MODELO_PATH):
        state = torch.load(config.MODELO_PATH, map_location=config.DEVICE, weights_only=True)
        modelo.load_state_dict(state)
    return modelo


def salvar_cerebro(modelo: CerebroEmBranco) -> None:
    os.makedirs(config.MODELOS_DIR, exist_ok=True)
    torch.save(modelo.state_dict(), config.MODELO_PATH)
