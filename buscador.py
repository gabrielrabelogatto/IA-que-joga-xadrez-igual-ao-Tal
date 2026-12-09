"""Buscador de Variantes (Minimax + Poda Alfa-Beta) guiado pela Rede Neural.

Combina:
1. Aberturas ensinadas em memoria/conhecimento.json
2. Intuição da rede neural PyTorch (ordenação de lances + cabeça de valor)
3. Pesos dinâmicos de estilo (captura, xeque, ataque ao rei, sacrifício, mate)
"""
from typing import Any, Dict, List, Tuple

import chess
import torch

import config
from cerebro import CerebroEmBranco, lance_para_indice, tabuleiro_para_tensor

VALOR_PECA = {
    chess.PAWN: 1.0,
    chess.KNIGHT: 3.0,
    chess.BISHOP: 3.2,
    chess.ROOK: 5.0,
    chess.QUEEN: 9.0,
    chess.KING: 0.0,
}

CASAS_CENTRAIS = {chess.D4, chess.E4, chess.D5, chess.E5}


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
    """Avalia o tabuleiro sob a ótica da IA usando os pesos ativos de estilo."""
    if board.is_checkmate():
        return -10000.0 if board.turn == cor_ia else 10000.0
    if board.is_stalemate() or board.is_insufficient_material():
        return 0.0

    # 1) Balanço material básico (escala pelo peso de captura/vitória ativo)
    fator_mat = 1.0 if pesos.get("captura", 0.0) > 0 or pesos.get("vitoria", 0.0) > 0 else 0.2
    score = 0.0
    for sq, piece in board.piece_map().items():
        val = VALOR_PECA[piece.piece_type] * fator_mat
        if piece.color == cor_ia:
            score += val
        else:
            score -= val

        # Controle do centro
        if sq in CASAS_CENTRAIS and pesos.get("controle_centro", 0.0) > 0:
            bonus_c = 0.25 * pesos["controle_centro"]
            score += bonus_c if piece.color == cor_ia else -bonus_c

    # 2) Pressão e ataque ao rei inimigo (estilo Tal quando peso ataque_rei está alto)
    peso_ataque = pesos.get("ataque_rei", 0.0)
    rei_inimigo = board.king(not cor_ia)
    if peso_ataque > 0 and rei_inimigo is not None:
        # Conta peças da IA atacando o rei inimigo ou casas ao redor
        zona_rei = [rei_inimigo] + [
            sq for sq in chess.SQUARES if chess.square_distance(sq, rei_inimigo) == 1
        ]
        atacantes = 0
        for sq in zona_rei:
            atacantes += len(board.attackers(cor_ia, sq))
        score += 0.12 * peso_ataque * atacantes

    # 3) Bônus de xeque ativo
    if board.is_check():
        bonus_xeque = 0.35 * max(0.5, pesos.get("xeque", 0.0))
        score += bonus_xeque if board.turn != cor_ia else -bonus_xeque

    return score


@torch.no_grad()
def _ordenar_lances_com_rede(
    modelo: CerebroEmBranco,
    board: chess.Board,
    limite_lances: int = 14,
) -> List[chess.Move]:
    """Usa a intuição da rede neural + capturas/xeques para ordenar os melhores candidatos."""
    legais = list(board.legal_moves)
    if not legais:
        return []

    x = tabuleiro_para_tensor(board).unsqueeze(0).to(config.DEVICE)
    logits, _ = modelo(x)
    logits_cpu = logits.squeeze(0).detach().cpu()

    pontuados: List[Tuple[float, chess.Move]] = []
    for mv in legais:
        score = float(logits_cpu[lance_para_indice(mv)].item())
        if board.is_capture(mv):
            score += 2.5
        if board.gives_check(mv):
            score += 2.0
        if mv.promotion == chess.QUEEN:
            score += 4.0
        pontuados.append((score, mv))

    pontuados.sort(key=lambda item: item[0], reverse=True)
    return [mv for _, mv in pontuados[:limite_lances]]


def _minimax(
    board: chess.Board,
    profundidade: int,
    alfa: float,
    beta: float,
    maximizando: bool,
    cor_ia: bool,
    pesos: Dict[str, float],
) -> float:
    if profundidade == 0 or board.is_game_over():
        return avaliar_posicao(board, pesos, cor_ia)

    # Ordenação rápida tática (capturas e xeques primeiro para podar mais)
    lances = sorted(
        board.legal_moves,
        key=lambda m: (board.is_capture(m), board.gives_check(m)),
        reverse=True,
    )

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


def escolher_melhor_lance(
    modelo: CerebroEmBranco,
    board: chess.Board,
    conhecimento: Dict[str, Any],
    profundidade: int = 2,
    usar_livro: bool = True,
) -> Tuple[chess.Move | None, str]:
    """Escolhe o melhor lance combinando Livro de Aberturas + Rede Neural + Alfa-Beta."""
    if board.is_game_over():
        return None, "fim"

    if usar_livro:
        lance_livro, nome_ab = buscar_lance_no_livro(board, conhecimento.get("aberturas", {}))
        if lance_livro is not None:
            return lance_livro, f"abertura:{nome_ab}"

    cor_ia = board.turn
    pesos = conhecimento.get("pesos_recompensa", {})
    candidatos = _ordenar_lances_com_rede(modelo, board, limite_lances=16)

    melhor_lance = candidatos[0]
    melhor_valor = -1e9

    for mv in candidatos:
        board.push(mv)
        if board.is_checkmate():
            board.pop()
            return mv, "mate_encontrado"
        val = _minimax(
            board,
            profundidade=max(0, profundidade - 1),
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

    return melhor_lance, f"busca_d{profundidade} ({melhor_valor:+.2f})"