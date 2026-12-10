"""Buscador Tático — MODO MAGO DE RIGA (Mikhail Tal).

Combina:
1. Livro de aberturas aprendido em memoria/conhecimento.json
2. Busca Alfa-Beta em profundidade 3 + extensão em xeques + Quiescence Search
3. Avaliação estilo Mikhail Tal:
   - Evita trocas de Damas para fugir de finais entediantes
   - Bônus não-linear quando 2+ peças cercam o rei inimigo (viabiliza sacrifícios reais)
   - Premia escudo de peões inimigo rasgado, rei preso no centro e colunas abertas
   - Contempt ativo: recusa empates passivos por repetição para buscar complicações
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
    chess.BISHOP: 335,
    chess.ROOK: 500,
    chess.QUEEN: 920,
    chess.KING: 20000,
}

# Peso ofensivo de cada peça ao atacar a zona do rei adversário
PESO_ATAQUE_PECA = {
    chess.PAWN: 1.0,
    chess.KNIGHT: 2.6,
    chess.BISHOP: 2.6,
    chess.ROOK: 3.2,
    chess.QUEEN: 4.5,
    chess.KING: 0.0,
}

PST_PEAO = [
     0,  0,  0,  0,  0,  0,  0,  0,
     5, 10, 10,-20,-20, 10, 10,  5,
     5, -5,-10,  0,  0,-10, -5,  5,
     0,  0,  0, 24, 24,  0,  0,  0,
     5,  8, 12, 30, 30, 12,  8,  5,
    12, 14, 22, 34, 34, 22, 14, 12,
    55, 55, 55, 55, 55, 55, 55, 55,
     0,  0,  0,  0,  0,  0,  0,  0,
]

PST_CAVALO = [
    -50,-40,-30,-30,-30,-30,-40,-50,
    -40,-20,  0,  5,  5,  0,-20,-40,
    -30,  5, 12, 18, 18, 12,  5,-30,
    -30,  5, 18, 24, 24, 18,  5,-30,
    -30,  8, 20, 26, 26, 20,  8,-30,
    -30,  5, 15, 22, 22, 15,  5,-30,
    -40,-20,  0,  5,  5,  0,-20,-40,
    -50,-40,-30,-30,-30,-30,-40,-50,
]

PST_BISPO = [
    -20,-10,-10,-10,-10,-10,-10,-20,
    -10,  5,  0,  0,  0,  0,  5,-10,
    -10, 10, 12, 12, 12, 12, 10,-10,
    -10,  5, 12, 14, 14, 12,  5,-10,
    -10,  8, 10, 14, 14, 10,  8,-10,
    -10,  5, 10, 12, 12, 10,  5,-10,
    -10,  0,  0,  0,  0,  0,  0,-10,
    -20,-10,-10,-10,-10,-10,-10,-20,
]

PST_TORRE = [
      0,  0,  0,  8,  8,  0,  0,  0,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
     -5,  0,  0,  0,  0,  0,  0, -5,
      8, 14, 14, 14, 14, 14, 14,  8,
      0,  0,  0,  0,  0,  0,  0,  0,
]

PST_DAMA = [
    -20,-10,-10, -5, -5,-10,-10,-20,
    -10,  0,  5,  0,  0,  0,  0,-10,
    -10,  5,  8,  8,  8,  8,  0,-10,
      0,  0,  8, 10, 10,  8,  0, -5,
     -5,  0,  8, 10, 10,  8,  0, -5,
    -10,  5,  8, 10, 10,  8,  5,-10,
    -10,  0,  5,  5,  5,  5,  0,-10,
    -20,-10,-10, -5, -5,-10,-10,-20,
]

PST_REI_MEIO = [
     20, 32, 12,  0,  0, 12, 32, 20,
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


def _intensidade_tal(pesos: Dict[str, float]) -> float:
    """Escala a agressividade de 1.0 (padrão) até 2.4 conforme as regras do Tal gravadas."""
    ataque = max(0.0, pesos.get("ataque_rei", 1.0))
    sacrificio = max(0.0, pesos.get("sacrificio_ativo", 1.0))
    bruto = 1.0 + 0.14 * (ataque + sacrificio)
    return min(2.4, max(1.0, bruto))


def avaliar_posicao(
    board: chess.Board,
    pesos: Dict[str, float],
    cor_ia: bool,
) -> float:
    """Avalia a posição em centipawns com DNA ofensivo do Mikhail Tal."""
    if board.is_checkmate():
        return -100000.0 if board.turn == cor_ia else 100000.0
    if board.is_stalemate() or board.is_insufficient_material():
        return -50.0  # Contempt: foge de empates chatos
    if board.can_claim_threefold_repetition():
        return -70.0  # Recusa repetir lances para buscar ataque

    cor_inimigo = not cor_ia
    fator_tal = _intensidade_tal(pesos)

    score = 0.0
    pecas = board.piece_map()
    ia_tem_dama = False
    inimigo_tem_dama = False

    for sq, piece in pecas.items():
        val = VALOR_PECA[piece.piece_type]
        pst_idx = sq if piece.color == chess.WHITE else chess.square_mirror(sq)
        pos_bonus = PSTS[piece.piece_type][pst_idx]
        total = val + pos_bonus
        if piece.color == cor_ia:
            score += total
            if piece.piece_type == chess.QUEEN:
                ia_tem_dama = True
        else:
            score -= total
            if piece.piece_type == chess.QUEEN:
                inimigo_tem_dama = True

    # 1) Evita trocar Damas no meio-jogo (mantém o tabuleiro vivo para caçar o rei!)
    if not ia_tem_dama and not inimigo_tem_dama and len(pecas) >= 12:
        score -= 65.0 * fator_tal
    elif ia_tem_dama and inimigo_tem_dama:
        score += 20.0 * fator_tal

    # 2) Ataque coordenado à zona do Rei inimigo (crescimento não-linear: 3+ peças justificam sacrifício!)
    rei_inimigo = board.king(cor_inimigo)
    if rei_inimigo is not None:
        zona_rei = [rei_inimigo] + [
            sq for sq in chess.SQUARES if chess.square_distance(sq, rei_inimigo) == 1
        ]
        forca_ataque = 0.0
        pecas_atacantes = set()

        for sq in zona_rei:
            for att_sq in board.attackers(cor_ia, sq):
                p = pecas.get(att_sq)
                if p is not None:
                    forca_ataque += PESO_ATAQUE_PECA[p.piece_type]
                    pecas_atacantes.add(att_sq)

        if len(pecas_atacantes) >= 2:
            # Bônus explosivo estilo Tal quando múltiplas peças cercam o rei adversário
            score += (forca_ataque ** 1.38) * 7.5 * fator_tal
        elif forca_ataque > 0:
            score += forca_ataque * 6.0 * fator_tal

        # 3) Escudo de peões do rei inimigo destruído (premia sacrifícios em f7/g7/h7!)
        if ia_tem_dama:
            rk = chess.square_rank(rei_inimigo)
            fk = chess.square_file(rei_inimigo)
            dir_escudo = -1 if cor_inimigo == chess.BLACK else 1
            rank_escudo = rk + dir_escudo
            if 0 <= rank_escudo <= 7:
                peoes_escudo = 0
                for df in (-1, 0, 1):
                    nf = fk + df
                    if 0 <= nf <= 7:
                        sq_e = chess.square(nf, rank_escudo)
                        pe = pecas.get(sq_e)
                        if pe and pe.color == cor_inimigo and pe.piece_type == chess.PAWN:
                            peoes_escudo += 1
                buracos = 3 - peoes_escudo
                score += buracos * 28.0 * fator_tal

            # 4) Rei inimigo preso no centro (d, e) sem rocar
            if fk in (3, 4) and ((cor_inimigo == chess.BLACK and rk == 7) or (cor_inimigo == chess.WHITE and rk == 0)):
                score += 38.0 * fator_tal

            # 5) Torres/Dama da IA em colunas abertas mirando o rei inimigo
            for sq, p in pecas.items():
                if p.color == cor_ia and p.piece_type in (chess.ROOK, chess.QUEEN):
                    if abs(chess.square_file(sq) - fk) <= 1:
                        score += 22.0 * fator_tal

    # 6) Bônus por manter a iniciativa com xeque
    if board.is_check():
        bonus_xeque = 32.0 * fator_tal
        score += bonus_xeque if board.turn != cor_ia else -bonus_xeque

    return score


def _pontuar_ordem_lance(
    board: chess.Board,
    mv: chess.Move,
    logits_cpu: torch.Tensor | None = None,
) -> float:
    """Ordenação MVV-LVA + Xeques + Promoções + Intuição da Rede Neural."""
    score = 0.0
    if mv.promotion == chess.QUEEN:
        score += 9500.0
    if board.gives_check(mv):
        score += 3200.0  # Prioriza calcular xeques e sacrifícios com xeque primeiro!
    if board.is_capture(mv):
        vitima = board.piece_at(mv.to_square)
        atacante = board.piece_at(mv.from_square)
        v_val = VALOR_PECA[vitima.piece_type] if vitima else 100
        a_val = VALOR_PECA[atacante.piece_type] if atacante else 100
        score += 5000.0 + (10 * v_val - a_val)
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
    """Continua calculando capturas após o horizonte para diferenciar sacrifício real de erro bobo."""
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
    tempo_max_seg: float = 2.5,
) -> Tuple[chess.Move | None, str]:
    """Escolhe o melhor lance no Modo Mago de Riga (Alfa-Beta + Quiescence + Extensão de Xeque)."""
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

        if idx >= 10 and (time.time() - inicio) > tempo_max_seg:
            break

    return melhor_lance, f"tal_d{profundidade} ({melhor_valor / 100.0:+.2f})"