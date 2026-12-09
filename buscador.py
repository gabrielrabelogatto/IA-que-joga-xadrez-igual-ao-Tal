"""Buscador Tático (Alfa-Beta + Quiescence Search + PST + Estilo Tal).

Combina:
1. Livro de aberturas aprendido em memoria/conhecimento.json
2. Busca Alfa-Beta em profundidade 3 com ordenação MVV-LVA + Rede Neural
3. Quiescence Search (continua calculando capturas para NUNCA entregar peças de graça)
4. Avaliação posicional (PST, segurança do rei, centro) + DNA de ataque do Mikhail Tal
"""
import time
from typing import Any, Dict, List, Tuple

import chess
import torch

import config
from cerebro import CerebroEmBranco, lance_para_indice, tabuleiro_para_tensor

VALOR_PECA = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 20000,
}

# Tabelas Posicionais (perspectiva das Brancas, índice 0 = a1 .. 63 = h8)
PST_PEAO = [
     0,  0,  0,  0,  0,  0,  0,  0,
     5, 10, 10,-20,-20, 10, 10,  5,
     5, -5,-10,  0,  0,-10, -5,  5,
     0,  0,  0, 22, 22,  0,  0,  0,
     5,  5, 10, 27, 27, 10,  5,  5,
    10, 10, 20, 30, 30, 20, 10, 10,
    50, 50, 50, 50, 50, 50, 50, 50,
     0,  0,  0,  0,  0,  0,  0,  0,
]

PST_CAVALO = [
    -50,-40,-30,-30,-30,-30,-40,-50,
    -40,-20,  0,  5,  5,  0,-20,-40,
    -30,  5, 10, 15, 15, 10,  5,-30,
    -30,  0, 15, 20, 20, 15,  0,-30,
    -30,  5, 15, 20, 20, 15,  5,-30,
    -30,  0, 10, 15, 15, 10,  0,-30,
    -40,-20,  0,  0,  0,  0,-20,-40,
    -50,-40,-30,-30,-30,-30,-40,-50,
]

PST_BISPO = [
    -20,-10,-10,-10,-10,-10,-10,-20,
    -10,  5,  0,  0,  0,  0,  5,-10,
    -10, 10, 10, 10, 10, 10, 10,-10,
    -10,  0, 10, 10, 10, 10,  0,-10,
    -10,  5,  5, 10, 10,  5,  5,-10,
    -10,  0,  5, 10, 10,  5,  0,-10,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -20,-10,-10,-10,-10,-10,-10,-20,
]

PST_TORRE = [
      0,  0,  0,  5,  5,  0,  0,  0,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
      5, 10, 10, 10, 10, 10, 10,  5,
      0,  0,  0,  0,  0,  0,  0,  0,
]

PST_DAMA = [
    -20,-10,-10, -5, -5,-10,-10,-20,
    -10,  0,  5,  0,  0,  0,  0,-10,
    -10,  5,  5,  5,  5,  5,  0,-10,
      0,  0,  5,  5,  5,  5,  0, -5,
     -5,  0,  5,  5,  5,  5,  0, -5,
    -10,  0,  5,  5,  5,  5,  0,-10,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -20,-10,-10, -5, -5,-10,-10,-20,
]

PST_REI_MEIO = [
     20, 30, 10,  0,  0, 10, 30, 20,
     20, 20,  0,  0,  0,  0, 20, 20,
    -10,-20,-20,-20,-20,-20,-20,-10,
    -20,-30,-30,-40,-40,-30,-30,-20,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
    -30,-40,-40,-50,-50,-40,-40,-30,
]

PSTS = {
    chess.PAWN: PST_PEAO,
    chess.KNIGHT: PST_CAVALO,
    chess.BISHOP: PST_BISPO,
    chess.ROOK: PST_TORRE,
    chess.QUEEN: PST_DAMA,
    chess.KING: PST_REI_MEIO,
}


def buscar_lance_no_livro(
    board: chess.Board,
    aberturas: Dict[str, Any],
) -> Tuple[chess.Move | None, str | None]:
    """Verifica se a posição atual bate com alguma abertura ensinada."""
    fen_atual = board.board_fen()
    turno_atual = board.turn

    for nome, info in aberturas.items():
        sim = chess.Board()
        for uci in info.get("lances_uci", []):
            try:
                mv = chess.Move.from_uci(uci)
            except ValueError:
                break
            if mv not in sim.legal_moves:
                break
            if sim.board_fen() == fen_atual and sim.turn == turno_atual:
                return mv, nome
            sim.push(mv)
    return None, None


def avaliar_posicao(
    board: chess.Board,
    pesos: Dict[str, float],
    cor_ia: bool,
) -> float:
    """Avalia a posição em centipawns sob a ótica da IA (positivo = melhor para IA)."""
    if board.is_checkmate():
        return -100000.0 if board.turn == cor_ia else 100000.0
    if board.is_stalemate() or board.is_insufficient_material() or board.can_claim_threefold_repetition():
        return 0.0

    score = 0.0
    for sq, piece in board.piece_map().items():
        val = VALOR_PECA[piece.piece_type]
        pst_idx = sq if piece.color == chess.WHITE else chess.square_mirror(sq)
        pos_bonus = PSTS[piece.piece_type][pst_idx]
        total = val + pos_bonus
        if piece.color == cor_ia:
            score += total
        else:
            score -= total

    # Pressão de ataque ao rei inimigo (Estilo Tal escalado pelo peso aprendido)
    peso_ataque = max(0.0, pesos.get("ataque_rei", 0.0))
    rei_inimigo = board.king(not cor_ia)
    if peso_ataque > 0 and rei_inimigo is not None:
        zona_rei = [rei_inimigo] + [
            sq for sq in chess.SQUARES if chess.square_distance(sq, rei_inimigo) == 1
        ]
        atacantes = sum(len(board.attackers(cor_ia, sq)) for sq in zona_rei)
        score += 8.0 * peso_ataque * atacantes

    # Bônus leve por dar xeque mantendo o ataque
    if board.is_check():
        bonus_xeque = 18.0 * max(0.5, pesos.get("xeque", 0.0))
        score += bonus_xeque if board.turn != cor_ia else -bonus_xeque

    return score


def _pontuar_ordem_lance(
    board: chess.Board,
    mv: chess.Move,
    logits_cpu: torch.Tensor | None = None,
) -> float:
    """Ordenação MVV-LVA + Promoções + Xeques + Intuição da Rede Neural."""
    score = 0.0
    if mv.promotion == chess.QUEEN:
        score += 9000.0
    if board.is_capture(mv):
        vitima = board.piece_at(mv.to_square)
        atacante = board.piece_at(mv.from_square)
        v_val = VALOR_PECA[vitima.piece_type] if vitima else 100
        a_val = VALOR_PECA[atacante.piece_type] if atacante else 100
        score += 5000.0 + (10 * v_val - a_val)
    if board.gives_check(mv):
        score += 1500.0
    if board.is_castling(mv):
        score += 800.0
    if logits_cpu is not None:
        score += float(logits_cpu[lance_para_indice(mv)].item()) * 10.0
    return score


def _ordenar_todos_lances(
    board: chess.Board,
    logits_cpu: torch.Tensor | None = None,
) -> List[chess.Move]:
    return sorted(
        board.legal_moves,
        key=lambda m: _pontuar_ordem_lance(board, m, logits_cpu),
        reverse=True,
    )


def _quiescence(
    board: chess.Board,
    alfa: float,
    beta: float,
    maximizando: bool,
    cor_ia: bool,
    pesos: Dict[str, float],
    prof_q: int = 4,
) -> float:
    """Continua calculando capturas após o horizonte para nunca entregar peças de graça."""
    stand_pat = avaliar_posicao(board, pesos, cor_ia)
    if prof_q <= 0 or board.is_game_over():
        return stand_pat

    if maximizando:
        if stand_pat >= beta:
            return beta
        if stand_pat > alfa:
            alfa = stand_pat

        capturas = [
            mv for mv in board.legal_moves
            if board.is_capture(mv) or mv.promotion == chess.QUEEN
        ]
        capturas.sort(key=lambda m: _pontuar_ordem_lance(board, m), reverse=True)

        for mv in capturas:
            board.push(mv)
            val = _quiescence(board, alfa, beta, False, cor_ia, pesos, prof_q - 1)
            board.pop()
            if val >= beta:
                return beta
            if val > alfa:
                alfa = val
        return alfa
    else:
        if stand_pat <= alfa:
            return alfa
        if stand_pat < beta:
            beta = stand_pat

        capturas = [
            mv for mv in board.legal_moves
            if board.is_capture(mv) or mv.promotion == chess.QUEEN
        ]
        capturas.sort(key=lambda m: _pontuar_ordem_lance(board, m), reverse=True)

        for mv in capturas:
            board.push(mv)
            val = _quiescence(board, alfa, beta, True, cor_ia, pesos, prof_q - 1)
            board.pop()
            if val <= alfa:
                return alfa
            if val < beta:
                beta = val
        return beta


def _minimax(
    board: chess.Board,
    profundidade: int,
    alfa: float,
    beta: float,
    maximizando: bool,
    cor_ia: bool,
    pesos: Dict[str, float],
) -> float:
    if board.is_game_over():
        return avaliar_posicao(board, pesos, cor_ia)
    if profundidade <= 0:
        return _quiescence(board, alfa, beta, maximizando, cor_ia, pesos, prof_q=4)

    lances = _ordenar_todos_lances(board)

    if maximizando:
        melhor = -1e9
        for mv in lances:
            board.push(mv)
            val = _minimax(board, profundidade - 1, alfa, beta, False, cor_ia, pesos)
            board.pop()
            if val > melhor:
                melhor = val
            if melhor > alfa:
                alfa = melhor
            if beta <= alfa:
                break
        return melhor
    else:
        pior = 1e9
        for mv in lances:
            board.push(mv)
            val = _minimax(board, profundidade - 1, alfa, beta, True, cor_ia, pesos)
            board.pop()
            if val < pior:
                pior = val
            if pior < beta:
                beta = pior
            if beta <= alfa:
                break
        return pior


@torch.no_grad()
def escolher_melhor_lance(
    modelo: CerebroEmBranco,
    board: chess.Board,
    conhecimento: Dict[str, Any],
    profundidade: int = 3,
    usar_livro: bool = True,
    tempo_max_seg: float = 2.0,
) -> Tuple[chess.Move | None, str]:
    """Escolhe o melhor lance avaliando TODOS os lances legais com Alfa-Beta + Quiescence."""
    if board.is_game_over():
        return None, "fim"

    if usar_livro:
        lance_livro, nome_ab = buscar_lance_no_livro(board, conhecimento.get("aberturas", {}))
        if lance_livro is not None:
            return lance_livro, f"abertura:{nome_ab}"

    cor_ia = board.turn
    pesos = conhecimento.get("pesos_recompensa", {})

    x = tabuleiro_para_tensor(board).unsqueeze(0).to(config.DEVICE)
    logits, _ = modelo(x)
    logits_cpu = logits.squeeze(0).detach().cpu()

    candidatos = _ordenar_todos_lances(board, logits_cpu)
    if not candidatos:
        return None, "sem_lances"

    melhor_lance = candidatos[0]
    melhor_valor = -1e9
    inicio = time.time()

    for idx, mv in enumerate(candidatos):
        board.push(mv)
        if board.is_checkmate():
            board.pop()
            return mv, "mate_encontrado"

        # Extensão tática: se der xeque, olha 1 lance mais fundo para achar sacrifícios de mate!
        prof_extra = 1 if (board.is_check() and profundidade >= 2) else 0
        val = _minimax(
            board,
            profundidade=max(0, profundidade - 1 + prof_extra),
            alfa=-1e9,
            beta=1e9,
            maximizando=False,
            cor_ia=cor_ia,
            pesos=pesos,
        )
        board.pop()

        if val > melhor_valor:
            melhor_valor = val
            melhor_lance = mv

        if idx >= 8 and (time.time() - inicio) > tempo_max_seg:
            break

    return melhor_lance, f"busca_d{profundidade} ({melhor_valor / 100.0:+.2f})"