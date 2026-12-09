"""Motor de treino acelerado (horas simuladas em minutos) + Bateria de Testes.

Usa aprendizado multi-rótulo para regras de movimento (aprende TODOS os lances
legais de cada posição de uma vez) + Policy Gradient para estilo/recompensas,
com barra de progresso em tempo real e salvamento periódico.
"""
import random
import time
from typing import Any, Dict, List, Tuple

import chess
import numpy as np
import torch
import torch.nn.functional as F

import config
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
    epocas: int = 12,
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
        optimizer.step()
        loss_final = float(loss.item())

    return loss_final


def _atualizar_lote(
    modelo: CerebroEmBranco,
    optimizer: torch.optim.Optimizer,
    lote_estados: List[torch.Tensor],
    lote_mascaras: List[torch.Tensor],
    lote_acoes: List[int],
    lote_vantagens: List[float],
    ensina_legalidade: bool,
) -> None:
    """Executa uma atualização em lote na GPU (muito mais rápido e estável)."""
    if not lote_estados:
        return

    modelo.train()
    xs = torch.stack(lote_estados).to(config.DEVICE)
    logits, _ = modelo(xs)

    loss_total = torch.tensor(0.0, device=config.DEVICE)

    # 1) Aprendizado multi-rótulo de legalidade: aprende todos os lances válidos da posição atual
    if ensina_legalidade and lote_mascaras:
        ys_mask = torch.stack(lote_mascaras).to(config.DEVICE)
        pos_weight = torch.full((4096,), 80.0, device=config.DEVICE)
        loss_leg = F.binary_cross_entropy_with_logits(
            logits, ys_mask, pos_weight=pos_weight
        )
        loss_total = loss_total + loss_leg

    # 2) Reforço de estilo/recompensa apenas em lances positivos (sem sabotar o aprendizado de legalidade)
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
    """Executa treino acelerado em lote na GPU/CPU com barra de progresso."""
    inicio = time.time()
    conhecimento = carregar_conhecimento()
    pesos = conhecimento["pesos_recompensa"]
    aberturas = conhecimento["aberturas"]

    modelo = carregar_ou_criar_cerebro()
    optimizer = torch.optim.Adam(modelo.parameters(), lr=config.LEARNING_RATE)

    episodios = max(5, int(horas_simuladas * config.EPISODIOS_POR_HORA_SIMULADA))

    loss_aberturas = 0.0
    if aberturas:
        loss_aberturas = treinar_aberturas_supervisionado(
            modelo, optimizer, aberturas, epocas=max(10, int(horas_simuladas * 15))
        )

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
                # Captura estado e máscara ANTES de qualquer lance alterar o tabuleiro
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
    """Avalia o estado atual do cérebro em legalidade, aberturas e partidas teste."""
    if modelo is None:
        modelo = carregar_ou_criar_cerebro()
    modelo.eval()
    conhecimento = carregar_conhecimento()
    aberturas = conhecimento["aberturas"]

    lances_testados = 0
    lances_legais_top1 = 0
    vitorias = 0
    empates = 0
    derrotas = 0
    capturas_feitas = 0
    xeques_dados = 0

    for _ in range(num_partidas):
        board = chess.Board()
        for _passo in range(60):
            if board.is_game_over():
                break
            if board.turn == chess.WHITE:
                x = tabuleiro_para_tensor(board).unsqueeze(0).to(config.DEVICE)
                logits, _ = modelo(x)
                top_idx = int(torch.argmax(logits, dim=-1).item())
                origem, destino = indice_para_casas(top_idx)
                move = chess.Move(origem, destino)
                move_prom = chess.Move(origem, destino, promotion=chess.QUEEN)

                lances_testados += 1
                if move in board.legal_moves:
                    lances_legais_top1 += 1
                    escolhido = move
                elif move_prom in board.legal_moves:
                    lances_legais_top1 += 1
                    escolhido = move_prom
                else:
                    derrotas += 1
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
        else:
            empates += 1
            continue

        if board.is_game_over():
            res = board.result()
            if res == "1-0":
                vitorias += 1
            elif res == "0-1":
                derrotas += 1
            else:
                empates += 1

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

    return {
        "partidas_avaliadas": num_partidas,
        "taxa_lances_legais_top1_pct": round(
            100.0 * lances_legais_top1 / max(1, lances_testados), 1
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
        "regras_ativas": [
            k for k, v in conhecimento["pesos_recompensa"].items() if v != 0.0
        ],
    }