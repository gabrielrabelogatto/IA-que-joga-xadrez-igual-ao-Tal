"""Motor de treino acelerado (horas simuladas em minutos) + Bateria de Testes.

Tudo roda em memória pura (headless) com python-chess + PyTorch na GPU/CPU.
A IA só recebe recompensas pelos critérios que o Ollama ensinou em memoria/conhecimento.json.
"""
import random
import time
from typing import Any, Dict, List, Tuple

import chess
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

    # Ataque próximo ao rei inimigo
    rei_inimigo = board_depois.king(board_depois.turn)
    if rei_inimigo is not None:
        dist = chess.square_distance(move.to_square, rei_inimigo)
        if dist <= 2:
            recompensa += pesos.get("ataque_rei", 0.0)

    # Sacrifício ativo: move peça para casa atacada pelo adversário criando ameaça/xeque
    if board_depois.is_attacked_by(board_depois.turn, move.to_square) and (
        board_depois.is_check() or board_antes.is_capture(move)
    ):
        recompensa += pesos.get("sacrificio_ativo", 0.0)

    return recompensa


def _escolher_lance_bruto(
    modelo: CerebroEmBranco,
    board: chess.Board,
    temperatura: float = 1.0,
) -> Tuple[int, chess.Move | None, bool, torch.Tensor]:
    """Escolhe um lance diretamente da cabeça 4096 (sem filtrar regras antes).

    Retorna: (indice_escolhido, move_se_legal, eh_legal, log_prob)
    """
    x = tabuleiro_para_tensor(board).unsqueeze(0).to(config.DEVICE)
    logits, _ = modelo(x)
    logits = logits.squeeze(0) / max(temperatura, 0.1)
    probs = F.softmax(logits, dim=-1)
    dist = torch.distributions.Categorical(probs)
    idx = int(dist.sample().item())
    log_prob = dist.log_prob(torch.tensor(idx, device=config.DEVICE))

    origem, destino = indice_para_casas(idx)
    move = chess.Move(origem, destino)
    # Se for promoção de peão, testa promoção para dama
    if move not in board.legal_moves:
        move_prom = chess.Move(origem, destino, promotion=chess.QUEEN)
        if move_prom in board.legal_moves:
            return idx, move_prom, True, log_prob
        return idx, None, False, log_prob
    return idx, move, True, log_prob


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


def treinar_acelerado(
    horas_simuladas: float = 1.0,
    foco: str = "geral",
) -> Dict[str, Any]:
    """Executa treino acelerado em GPU/CPU e roda bateria de avaliação ao final."""
    inicio = time.time()
    conhecimento = carregar_conhecimento()
    pesos = conhecimento["pesos_recompensa"]
    aberturas = conhecimento["aberturas"]

    modelo = carregar_ou_criar_cerebro()
    optimizer = torch.optim.Adam(modelo.parameters(), lr=config.LEARNING_RATE)

    episodios = max(5, int(horas_simuladas * config.EPISODIOS_POR_HORA_SIMULADA))

    # 1) Se já existem aberturas ensinadas, reforça primeiro
    loss_aberturas = 0.0
    if aberturas:
        loss_aberturas = treinar_aberturas_supervisionado(
            modelo, optimizer, aberturas, epocas=max(10, int(horas_simuladas * 15))
        )

    # 2) Treino acelerado por reforço + aprendizado de legalidade
    modelo.train()
    tentativas_legais = 0
    tentativas_totais = 0
    soma_recompensas = 0.0

    ensina_legalidade = (
        pesos.get("lance_legal", 0.0) > 0.0
        or pesos.get("penalidade_lance_ilegal", 0.0) < 0.0
    )

    for _ in range(episodios):
        board = chess.Board()
        log_probs: List[torch.Tensor] = []
        recompensas: List[float] = []

        # Lote supervisionado auxiliar de lances legais quando a regra de legalidade foi ensinada
        estados_legais: List[torch.Tensor] = []
        alvos_legais: List[int] = []

        for _passo in range(config.PASSOS_MAX_POR_PARTIDA):
            if board.is_game_over():
                break

            if board.turn == chess.WHITE:
                idx, move_legal, eh_legal, log_prob = _escolher_lance_bruto(
                    modelo, board, temperatura=1.0
                )
                tentativas_totais += 1

                if eh_legal and move_legal is not None:
                    tentativas_legais += 1
                    board_antes = board.copy()
                    board.push(move_legal)
                    r = calcular_recompensa_dinamica(board_antes, move_legal, board, pesos)
                else:
                    r = pesos.get("penalidade_lance_ilegal", 0.0)
                    # Registra um lance legal válido para ajudar o cérebro a aprender as regras
                    if ensina_legalidade:
                        legais = list(board.legal_moves)
                        if legais:
                            escolhido = random.choice(legais)
                            estados_legais.append(tabuleiro_para_tensor(board))
                            alvos_legais.append(lance_para_indice(escolhido))
                            board.push(escolhido)
                    else:
                        # Sem regra ensinada, o tabuleiro não sabe corrigir e encerra o turno
                        break

                log_probs.append(log_prob)
                recompensas.append(r)
                soma_recompensas += r
            else:
                # Adversário de treino (lances aleatórios na v1 beta)
                legais = list(board.legal_moves)
                if not legais:
                    break
                board.push(random.choice(legais))

        # Atualiza rede neural (Policy Gradient + correção de legalidade se ensinada)
        optimizer.zero_grad()
        loss_total = torch.tensor(0.0, device=config.DEVICE)

        if log_probs and any(r != 0.0 for r in recompensas):
            retorno = 0.0
            retornos = []
            for r in reversed(recompensas):
                retorno = r + 0.95 * retorno
                retornos.insert(0, retorno)
            retornos_t = torch.tensor(retornos, dtype=torch.float32, device=config.DEVICE)
            if len(retornos_t) > 1 and retornos_t.std() > 1e-6:
                retornos_t = (retornos_t - retornos_t.mean()) / (retornos_t.std() + 1e-6)
            pg_loss = sum(-lp * g for lp, g in zip(log_probs, retornos_t))
            loss_total = loss_total + pg_loss

        if estados_legais and ensina_legalidade:
            xs_leg = torch.stack(estados_legais).to(config.DEVICE)
            ys_leg = torch.tensor(alvos_legais, dtype=torch.long, device=config.DEVICE)
            logits_leg, _ = modelo(xs_leg)
            loss_total = loss_total + F.cross_entropy(logits_leg, ys_leg)

        if loss_total.requires_grad:
            loss_total.backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            optimizer.step()

    salvar_cerebro(modelo)

    conhecimento["geracao"] += 1
    conhecimento["horas_simuladas_totais"] = round(
        conhecimento["horas_simuladas_totais"] + horas_simuladas, 2
    )
    conhecimento["partidas_treinadas"] += episodios
    salvar_conhecimento(conhecimento)

    tempo_real = round(time.time() - inicio, 2)

    # 3) Roda teste oficial ao final do treino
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

    # Teste 1: Taxa de lances legais (top-1 bruto do cérebro sem ajuda)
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
                    # Se tentou lance ilegal no teste, a partida de teste encerra como derrota técnica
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

    # Teste 2: Memória das aberturas ensinadas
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
