"""Motor de treino acelerado v2 (horas simuladas em minutos) + Desafios Táticos + Avaliação.

Melhorias da Beta v2:
- Fixa as aberturas ensinadas no FINAL do treino para não serem esquecidas.
- Inclui bateria de Desafios Táticos estilo Tal (mates, sacrifícios, ataques ao rei)
  que treinam e testam a rede neural + busca de variantes.
- Avalia tanto a intuição bruta (legalidade top-1) quanto o jogo completo com Minimax.
"""
import random
import time
from typing import Any, Dict, List, Tuple

import chess
import numpy as np
import torch
import torch.nn.functional as F

import config
from buscador import escolher_melhor_lance
from cerebro import (
    CerebroEmBranco,
    carregar_ou_criar_cerebro,
    indice_para_casas,
    lance_para_indice,
    salvar_cerebro,
    tabuleiro_para_tensor,
)
from memoria import (
    carregar_conhecimento,
    registrar_teste,
    salvar_conhecimento,
)

CASAS_CENTRAIS = {chess.D4, chess.E4, chess.D5, chess.E5}

# Desafios táticos estilo Tal (mates rápidos, sacrifícios de dama/torre e ataque ao rei)
DESAFIOS_TATICOS_TAL = [
    {
        "nome": "Mate do Pastor (f7)",
        "tema": "ataque_rei",
        "fen": "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
        "solucoes": ["h5f7"],
    },
    {
        "nome": "Mate na 8ª fileira (Torre)",
        "tema": "xeque_mate",
        "fen": "6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1",
        "solucoes": ["d1d8"],
    },
    {
        "nome": "Sacrifício de Dama para Mate Sufocado/Fileira",
        "tema": "sacrificio_ativo",
        "fen": "r4rk1/ppp2ppp/8/8/8/8/PPP2PPP/3Q1RK1 w - - 0 1",
        "solucoes": ["d1d8"],
    },
    {
        "nome": "Ataque de Dama + Bispo em h7",
        "tema": "ataque_rei",
        "fen": "r1bq1rk1/ppp2ppp/2n5/3np3/2B5/5Q2/PPPP1PPP/RNB2RK1 w - - 0 8",
        "solucoes": ["c4d5", "f3f7"],
    },
    {
        "nome": "Mate de Cavalo e Dama em g7",
        "tema": "ataque_rei",
        "fen": "r1b2rk1/pppp1ppp/2n5/4P1N1/8/6Q1/PPPP1PPP/R1B2RK1 w - - 0 10",
        "solucoes": ["g3h3", "g3g7", "g5h7"],
    },
    {
        "nome": "Mate em 1 com Dama apoiada pelo Bispo",
        "tema": "xeque_mate",
        "fen": "r2q1rk1/ppp2ppp/2n5/3p4/2B5/5Q2/PPPP1PPP/R1B2RK1 w - - 0 10",
        "solucoes": ["c4d5", "f3f7"],
    },
]


def calcular_recompensa_dinamica(
    board_antes: chess.Board,
    move: chess.Move,
    board_depois: chess.Board,
    pesos: Dict[str, float],
) -> float:
    """Calcula recompensa exclusivamente usando os pesos ensinados pelo Ollama."""
    recompensa = pesos.get("lance_legal", 0.0)

    if board_antes.is_capture(move):
        recompensa += pesos.get("captura", 0.0)

    if board_depois.is_check():
        recompensa += pesos.get("xeque", 0.0)

    if board_depois.is_checkmate():
        recompensa += pesos.get("xeque_mate", 0.0) + pesos.get("vitoria", 0.0)

    if move.to_square in CASAS_CENTRAIS:
        recompensa += pesos.get("controle_centro", 0.0)

    peca_movida = board_antes.piece_at(move.from_square)
    if peca_movida and peca_movida.piece_type in (chess.KNIGHT, chess.BISHOP):
        rank_origem = chess.square_rank(move.from_square)
        if (board_antes.turn == chess.WHITE and rank_origem == 0) or (
            board_antes.turn == chess.BLACK and rank_origem == 7
        ):
            recompensa += pesos.get("desenvolvimento", 0.0)

    rei_inimigo = board_depois.king(board_depois.turn)
    if rei_inimigo is not None:
        dist = chess.square_distance(move.to_square, rei_inimigo)
        if dist <= 2:
            recompensa += pesos.get("ataque_rei", 0.0)

    if board_depois.is_attacked_by(board_depois.turn, move.to_square) and (
        board_depois.is_check() or board_antes.is_capture(move)
    ):
        recompensa += pesos.get("sacrificio_ativo", 0.0)

    return recompensa


def _mascara_lances_legais(board: chess.Board) -> torch.Tensor:
    """Vetor binário (4096,) com 1.0 para TODOS os lances legais da posição."""
    mascara = np.zeros(4096, dtype=np.float32)
    for mv in board.legal_moves:
        mascara[lance_para_indice(mv)] = 1.0
    return torch.from_numpy(mascara)


@torch.no_grad()
def _escolher_lance_bruto(
    modelo: CerebroEmBranco,
    board: chess.Board,
    epsilon: float = 0.10,
) -> Tuple[int, chess.Move | None, bool]:
    """Escolhe um lance diretamente da cabeça 4096 (sem filtrar regras antes)."""
    if random.random() < epsilon:
        idx = random.randint(0, 4095)
    else:
        x = tabuleiro_para_tensor(board).unsqueeze(0).to(config.DEVICE)
        logits, _ = modelo(x)
        probs = F.softmax(logits.squeeze(0), dim=-1)
        idx = int(torch.distributions.Categorical(probs).sample().item())

    origem, destino = indice_para_casas(idx)
    move = chess.Move(origem, destino)
    if move not in board.legal_moves:
        move_prom = chess.Move(origem, destino, promotion=chess.QUEEN)
        if move_prom in board.legal_moves:
            return idx, move_prom, True
        return idx, None, False
    return idx, move, True


def treinar_aberturas_supervisionado(
    modelo: CerebroEmBranco,
    optimizer: torch.optim.Optimizer,
    aberturas: Dict[str, Any],
    epocas: int = 35,
) -> float:
    """Treina a rede neural para memorizar as sequências de aberturas ensinadas."""
    exemplos: List[Tuple[torch.Tensor, int]] = []
    for info in aberturas.values():
        board = chess.Board()
        for uci in info.get("lances_uci", []):
            try:
                move = chess.Move.from_uci(uci)
            except ValueError:
                break
            if move not in board.legal_moves:
                break
            exemplos.append((tabuleiro_para_tensor(board), lance_para_indice(move)))
            board.push(move)

    if not exemplos:
        return 0.0

    modelo.train()
    loss_final = 0.0
    xs = torch.stack([e[0] for e in exemplos]).to(config.DEVICE)
    ys = torch.tensor([e[1] for e in exemplos], dtype=torch.long, device=config.DEVICE)

    for _ in range(epocas):
        optimizer.zero_grad()
        logits, _ = modelo(xs)
        loss = F.cross_entropy(logits, ys)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
        optimizer.step()
        loss_final = float(loss.item())

    return loss_final


def treinar_desafios_taticos(
    modelo: CerebroEmBranco,
    optimizer: torch.optim.Optimizer,
    epocas: int = 15,
) -> float:
    """Reforça padrões táticos de ataque ao rei e mate na rede neural."""
    exemplos: List[Tuple[torch.Tensor, int]] = []
    for d in DESAFIOS_TATICOS_TAL:
        board = chess.Board(d["fen"])
        for uci in d["solucoes"]:
            mv = chess.Move.from_uci(uci)
            if mv in board.legal_moves:
                exemplos.append((tabuleiro_para_tensor(board), lance_para_indice(mv)))

    if not exemplos:
        return 0.0

    modelo.train()
    xs = torch.stack([e[0] for e in exemplos]).to(config.DEVICE)
    ys = torch.tensor([e[1] for e in exemplos], dtype=torch.long, device=config.DEVICE)
    loss_final = 0.0
    for _ in range(epocas):
        optimizer.zero_grad()
        logits, _ = modelo(xs)
        loss = F.cross_entropy(logits, ys)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
        optimizer.step()
        loss_final = float(loss.item())
    return loss_final


def rodar_desafios_taticos(
    modelo: CerebroEmBranco | None = None,
    profundidade: int = 2,
) -> Dict[str, Any]:
    """Testa a IA com busca Alfa-Beta nos desafios táticos estilo Tal."""
    if modelo is None:
        modelo = carregar_ou_criar_cerebro()
    modelo.eval()
    conhecimento = carregar_conhecimento()

    resolvidos = 0
    detalhes: List[Dict[str, Any]] = []
    for d in DESAFIOS_TATICOS_TAL:
        board = chess.Board(d["fen"])
        lance, motivo = escolher_melhor_lance(
            modelo, board, conhecimento, profundidade=profundidade, usar_livro=False
        )
        uci_jogado = lance.uci() if lance else "nenhum"
        acertou = uci_jogado in d["solucoes"]
        if acertou:
            resolvidos += 1
        detalhes.append(
            {
                "desafio": d["nome"],
                "jogado": uci_jogado,
                "esperado": d["solucoes"],
                "acertou": acertou,
                "motivo": motivo,
            }
        )

    return {
        "resolvidos": resolvidos,
        "total": len(DESAFIOS_TATICOS_TAL),
        "taxa_acerto_pct": round(100.0 * resolvidos / max(1, len(DESAFIOS_TATICOS_TAL)), 1),
        "detalhes": detalhes,
    }


def _atualizar_lote(
    modelo: CerebroEmBranco,
    optimizer: torch.optim.Optimizer,
    lote_estados: List[torch.Tensor],
    lote_mascaras: List[torch.Tensor],
    lote_acoes: List[int],
    lote_vantagens: List[float],
    ensina_legalidade: bool,
) -> None:
    """Executa uma atualização em lote na GPU."""
    if not lote_estados:
        return

    modelo.train()
    xs = torch.stack(lote_estados).to(config.DEVICE)
    logits, _ = modelo(xs)

    loss_total = torch.tensor(0.0, device=config.DEVICE)

    if ensina_legalidade and lote_mascaras:
        ys_mask = torch.stack(lote_mascaras).to(config.DEVICE)
        pos_weight = torch.full((4096,), 80.0, device=config.DEVICE)
        loss_leg = F.binary_cross_entropy_with_logits(
            logits, ys_mask, pos_weight=pos_weight
        )
        loss_total = loss_total + loss_leg

    indices_pos = [i for i, v in enumerate(lote_vantagens) if v > 0.0]
    if indices_pos:
        acoes_t = torch.tensor(
            [lote_acoes[i] for i in indices_pos], dtype=torch.long, device=config.DEVICE
        )
        vant_t = torch.tensor(
            [lote_vantagens[i] for i in indices_pos],
            dtype=torch.float32,
            device=config.DEVICE,
        )
        log_probs = F.log_softmax(logits[indices_pos], dim=-1)
        log_prob_acao = log_probs.gather(1, acoes_t.unsqueeze(1)).squeeze(1)
        loss_pg = -(log_prob_acao * vant_t).mean()
        loss_total = loss_total + 0.15 * loss_pg

    if loss_total.requires_grad:
        optimizer.zero_grad()
        loss_total.backward()
        torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
        optimizer.step()


def treinar_acelerado(
    horas_simuladas: float = 1.0,
    foco: str = "geral",
) -> Dict[str, Any]:
    """Executa treino acelerado em lote na GPU/CPU, fixa aberturas e táticas no final."""
    inicio = time.time()
    conhecimento = carregar_conhecimento()
    pesos = conhecimento["pesos_recompensa"]
    aberturas = conhecimento["aberturas"]

    modelo = carregar_ou_criar_cerebro()
    optimizer = torch.optim.Adam(modelo.parameters(), lr=config.LEARNING_RATE)

    episodios = max(5, int(horas_simuladas * config.EPISODIOS_POR_HORA_SIMULADA))

    ensina_legalidade = (
        pesos.get("lance_legal", 0.0) > 0.0
        or pesos.get("penalidade_lance_ilegal", 0.0) < 0.0
    )

    tentativas_legais = 0
    tentativas_totais = 0
    soma_recompensas = 0.0

    lote_estados: List[torch.Tensor] = []
    lote_mascaras: List[torch.Tensor] = []
    lote_acoes: List[int] = []
    lote_vantagens: List[float] = []
    tamanho_lote = 128

    intervalo_log = max(1, episodios // 10)

    for ep in range(1, episodios + 1):
        board = chess.Board()
        modelo.eval()

        for _passo in range(config.PASSOS_MAX_POR_PARTIDA):
            if board.is_game_over():
                break

            if board.turn == chess.WHITE:
                estado_t = tabuleiro_para_tensor(board)
                mascara_t = _mascara_lances_legais(board) if ensina_legalidade else None

                idx, move_legal, eh_legal = _escolher_lance_bruto(
                    modelo, board, epsilon=0.10
                )
                tentativas_totais += 1

                if eh_legal and move_legal is not None:
                    tentativas_legais += 1
                    board_antes = board.copy()
                    board.push(move_legal)
                    r = calcular_recompensa_dinamica(board_antes, move_legal, board, pesos)
                else:
                    r = pesos.get("penalidade_lance_ilegal", 0.0)
                    if ensina_legalidade:
                        legais = list(board.legal_moves)
                        if legais:
                            board.push(random.choice(legais))
                    else:
                        break

                soma_recompensas += r
                lote_estados.append(estado_t)
                if mascara_t is not None:
                    lote_mascaras.append(mascara_t)
                lote_acoes.append(idx)
                lote_vantagens.append(r)

                if len(lote_estados) >= tamanho_lote:
                    _atualizar_lote(
                        modelo,
                        optimizer,
                        lote_estados,
                        lote_mascaras,
                        lote_acoes,
                        lote_vantagens,
                        ensina_legalidade,
                    )
                    lote_estados.clear()
                    lote_mascaras.clear()
                    lote_acoes.clear()
                    lote_vantagens.clear()
                    modelo.eval()
            else:
                legais = list(board.legal_moves)
                if not legais:
                    break
                board.push(random.choice(legais))

        if ep % intervalo_log == 0 or ep == episodios:
            pct_ep = int(100 * ep / episodios)
            pct_leg = 100.0 * tentativas_legais / max(1, tentativas_totais)
            decorrido = time.time() - inicio
            print(
                f"  [Treino] {ep}/{episodios} ({pct_ep}%) | "
                f"Lances legais: {pct_leg:.1f}% | {decorrido:.1f}s",
                flush=True,
            )

        if ep % 400 == 0:
            salvar_cerebro(modelo)

    _atualizar_lote(
        modelo,
        optimizer,
        lote_estados,
        lote_mascaras,
        lote_acoes,
        lote_vantagens,
        ensina_legalidade,
    )

    # Fixa táticas e aberturas NO FINAL do treino para não serem sobrescritas
    if pesos.get("ataque_rei", 0.0) > 0 or pesos.get("xeque_mate", 0.0) > 0:
        treinar_desafios_taticos(modelo, optimizer, epocas=15)

    loss_aberturas = 0.0
    if aberturas:
        loss_aberturas = treinar_aberturas_supervisionado(
            modelo, optimizer, aberturas, epocas=40
        )

    salvar_cerebro(modelo)

    conhecimento["geracao"] += 1
    conhecimento["horas_simuladas_totais"] = round(
        conhecimento["horas_simuladas_totais"] + horas_simuladas, 2
    )
    conhecimento["partidas_treinadas"] += episodios
    salvar_conhecimento(conhecimento)

    tempo_real = round(time.time() - inicio, 2)

    resultado_teste = avaliar_ia(modelo=modelo, num_partidas=10)
    resultado_teste["treino"] = {
        "horas_simuladas": horas_simuladas,
        "tempo_real_segundos": tempo_real,
        "episodios_rodados": episodios,
        "foco": foco,
        "loss_aberturas": round(loss_aberturas, 4),
        "taxa_legalidade_durante_treino_pct": round(
            100.0 * tentativas_legais / max(1, tentativas_totais), 1
        ),
        "recompensa_media_por_episodio": round(soma_recompensas / max(1, episodios), 3),
        "geracao_atual": conhecimento["geracao"],
    }
    registrar_teste(resultado_teste)
    return resultado_teste


@torch.no_grad()
def avaliar_ia(
    modelo: CerebroEmBranco | None = None,
    num_partidas: int = 10,
) -> Dict[str, Any]:
    """Avalia intuição bruta (legalidade + aberturas) e partidas reais com Busca Alfa-Beta."""
    if modelo is None:
        modelo = carregar_ou_criar_cerebro()
    modelo.eval()
    conhecimento = carregar_conhecimento()
    aberturas = conhecimento["aberturas"]

    # 1) Teste de intuição bruta (sem busca): mede a taxa real de lances legais da rede
    lances_brutos_testados = 0
    lances_brutos_legais = 0
    for _ in range(5):
        board = chess.Board()
        for _passo in range(25):
            if board.is_game_over():
                break
            if board.turn == chess.WHITE:
                x = tabuleiro_para_tensor(board).unsqueeze(0).to(config.DEVICE)
                logits, _ = modelo(x)
                top_idx = int(torch.argmax(logits, dim=-1).item())
                origem, destino = indice_para_casas(top_idx)
                mv = chess.Move(origem, destino)
                mv_p = chess.Move(origem, destino, promotion=chess.QUEEN)
                lances_brutos_testados += 1
                if mv in board.legal_moves:
                    lances_brutos_legais += 1
                    board.push(mv)
                elif mv_p in board.legal_moves:
                    lances_brutos_legais += 1
                    board.push(mv_p)
                else:
                    break
            else:
                legais = list(board.legal_moves)
                if not legais:
                    break
                board.push(random.choice(legais))

    # 2) Partidas reais usando Cérebro + Busca de Variantes (Minimax Alfa-Beta d=2)
    vitorias = 0
    empates = 0
    derrotas = 0
    capturas_feitas = 0
    xeques_dados = 0

    for _ in range(num_partidas):
        board = chess.Board()
        for _passo in range(80):
            if board.is_game_over():
                break
            if board.turn == chess.WHITE:
                escolhido, _motivo = escolher_melhor_lance(
                    modelo, board, conhecimento, profundidade=2, usar_livro=True
                )
                if escolhido is None:
                    break
                if board.is_capture(escolhido):
                    capturas_feitas += 1
                board.push(escolhido)
                if board.is_check():
                    xeques_dados += 1
            else:
                legais = list(board.legal_moves)
                if not legais:
                    break
                board.push(random.choice(legais))

        if board.is_game_over():
            res = board.result()
            if res == "1-0":
                vitorias += 1
            elif res == "0-1":
                derrotas += 1
            else:
                empates += 1
        else:
            empates += 1

    # 3) Memória de aberturas na rede neural
    acertos_abertura = 0
    total_lances_abertura = 0
    for info in aberturas.values():
        board = chess.Board()
        for uci in info.get("lances_uci", []):
            try:
                esperado = chess.Move.from_uci(uci)
            except ValueError:
                break
            if esperado not in board.legal_moves:
                break
            x = tabuleiro_para_tensor(board).unsqueeze(0).to(config.DEVICE)
            logits, _ = modelo(x)
            top_idx = int(torch.argmax(logits, dim=-1).item())
            total_lances_abertura += 1
            if top_idx == lance_para_indice(esperado):
                acertos_abertura += 1
            board.push(esperado)

    # 4) Bateria rápida de desafios táticos estilo Tal
    taticas = rodar_desafios_taticos(modelo=modelo, profundidade=2)

    return {
        "partidas_avaliadas": num_partidas,
        "taxa_lances_legais_top1_pct": round(
            100.0 * lances_brutos_legais / max(1, lances_brutos_testados), 1
        ),
        "vitorias": vitorias,
        "empates": empates,
        "derrotas": derrotas,
        "capturas_feitas": capturas_feitas,
        "xeques_dados": xeques_dados,
        "aberturas_ensinadas_total": len(aberturas),
        "acerto_aberturas_pct": round(
            100.0 * acertos_abertura / max(1, total_lances_abertura), 1
        )
        if total_lances_abertura > 0
        else None,
        "desafios_taticos_tal": f"{taticas['resolvidos']}/{taticas['total']} ({taticas['taxa_acerto_pct']}%)",
        "regras_ativas": [
            k for k, v in conhecimento["pesos_recompensa"].items() if v != 0.0
        ],
    }