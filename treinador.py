"""Motor de Treino v3 — Stockfish Sparring (Offline) + Imitação de PGN (Tal) + Cabeça de Valor.

O Stockfish é usado APENAS como professor/adversário de treino no seu PC.
Na hora de jogar no Roblox (jogar_roblox.py), quem joga é 100% a sua rede neural + buscador.

Como usar:
- Coloque o 'stockfish.exe' em: motor/stockfish.exe (opcional; sem ele usa Self-Play).
- Coloque arquivos .pgn (ex: partidas reais do Mikhail Tal) na pasta: pgns/
"""
import glob
import os
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import chess
import chess.engine
import chess.pgn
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

MOTOR_DIR = os.path.join(config.BASE_DIR, "motor")
PGNS_DIR = os.path.join(config.BASE_DIR, "pgns")
CASAS_CENTRAIS = {chess.D4, chess.E4, chess.D5, chess.E5}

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


def localizar_stockfish() -> Optional[str]:
    """Procura automaticamente por stockfish*.exe em motor/ ou na raiz do projeto."""
    os.makedirs(MOTOR_DIR, exist_ok=True)
    os.makedirs(PGNS_DIR, exist_ok=True)
    padroes = [
        os.path.join(MOTOR_DIR, "stockfish*.exe"),
        os.path.join(MOTOR_DIR, "stockfish*"),
        os.path.join(config.BASE_DIR, "stockfish*.exe"),
    ]
    for padrao in padroes:
        encontrados = sorted(glob.glob(padrao))
        for caminho in encontrados:
            if os.path.isfile(caminho):
                return caminho
    return None


def listar_pgns() -> List[str]:
    """Lista todos os arquivos .pgn colocados na pasta pgns/."""
    os.makedirs(PGNS_DIR, exist_ok=True)
    return sorted(glob.glob(os.path.join(PGNS_DIR, "*.pgn")))


def _abrir_stockfish(elo: int = 1500) -> Optional[chess.engine.SimpleEngine]:
    caminho = localizar_stockfish()
    if not caminho:
        return None
    try:
        eng = chess.engine.SimpleEngine.popen_uci(caminho)
        try:
            eng.configure({"UCI_LimitStrength": True, "UCI_Elo": max(1320, min(2800, elo))})
        except Exception:
            pass
        return eng
    except Exception as exc:
        print(f"  [Aviso] Não consegui abrir Stockfish em {caminho}: {exc}")
        return None


def _score_para_valor(info: Dict[str, Any], cor: bool) -> float:
    """Converte avaliação do Stockfish em valor contínuo entre -1.0 e +1.0."""
    sc = info.get("score")
    if sc is None:
        return 0.0
    rel = sc.pov(cor)
    if rel.is_mate():
        return 1.0 if (rel.mate() or 0) > 0 else -1.0
    cp = rel.score(mate_score=10000) or 0
    return float(np.tanh(cp / 400.0))


def treinar_com_pgn(
    epocas: int = 4,
    max_partidas: int = 250,
    usar_stockfish_avaliador: bool = False,
) -> Dict[str, Any]:
    """Treina a rede neural (Política + Valor) imitando partidas reais em arquivos .pgn (ex.: Tal)."""
    arquivos = listar_pgns()
    if not arquivos:
        return {
            "erro": (
                f"Nenhum arquivo .pgn encontrado em '{PGNS_DIR}'. "
                "Baixe um arquivo .pgn (ex: partidas do Mikhail Tal) e coloque nessa pasta."
            )
        }

    inicio = time.time()
    modelo = carregar_ou_criar_cerebro()
    optimizer = torch.optim.Adam(modelo.parameters(), lr=config.LEARNING_RATE)
    conhecimento = carregar_conhecimento()

    engine = _abrir_stockfish(elo=2400) if usar_stockfish_avaliador else None

    estados: List[torch.Tensor] = []
    alvos_politica: List[int] = []
    alvos_valor: List[float] = []
    partidas_lidas = 0

    print(f"  [PGN] Lendo até {max_partidas} partidas de {len(arquivos)} arquivo(s) .pgn...")

    try:
        for arq in arquivos:
            with open(arq, "r", encoding="utf-8", errors="ignore") as f:
                while partidas_lidas < max_partidas:
                    game = chess.pgn.read_game(f)
                    if game is None:
                        break
                    partidas_lidas += 1
                    res_str = game.headers.get("Result", "*")
                    val_brancas = 1.0 if res_str == "1-0" else (-1.0 if res_str == "0-1" else 0.0)

                    board = game.board()
                    for mv in game.mainline_moves():
                        if mv not in board.legal_moves:
                            break
                        v_alvo = val_brancas if board.turn == chess.WHITE else -val_brancas
                        if engine is not None and len(estados) % 4 == 0:
                            try:
                                info = engine.analyse(board, chess.engine.Limit(time=0.01))
                                v_alvo = _score_para_valor(info, board.turn)
                            except Exception:
                                pass

                        estados.append(tabuleiro_para_tensor(board))
                        alvos_politica.append(lance_para_indice(mv))
                        alvos_valor.append(v_alvo)
                        board.push(mv)
    finally:
        if engine is not None:
            engine.quit()

    if not estados:
        return {"erro": "Não foi possível extrair posições válidas dos arquivos .pgn."}

    print(f"  [PGN] {partidas_lidas} partidas | {len(estados)} posições extraídas. Treinando na {config.DEVICE.upper()}...")

    xs_all = torch.stack(estados)
    yp_all = torch.tensor(alvos_politica, dtype=torch.long)
    yv_all = torch.tensor(alvos_valor, dtype=torch.float32).unsqueeze(1)

    n = len(estados)
    batch_size = 256
    modelo.train()
    loss_pol_final = 0.0
    loss_val_final = 0.0

    for epoca in range(1, epocas + 1):
        perm = torch.randperm(n)
        soma_lp, soma_lv, passos = 0.0, 0.0, 0
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            xb = xs_all[idx].to(config.DEVICE)
            yp = yp_all[idx].to(config.DEVICE)
            yv = yv_all[idx].to(config.DEVICE)

            optimizer.zero_grad()
            logits, valor = modelo(xb)
            lp = F.cross_entropy(logits, yp)
            lv = F.mse_loss(valor, yv)
            loss = lp + 0.5 * lv
            loss.backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            optimizer.step()

            soma_lp += float(lp.item())
            soma_lv += float(lv.item())
            passos += 1

        loss_pol_final = soma_lp / max(1, passos)
        loss_val_final = soma_lv / max(1, passos)
        print(
            f"  [PGN] Época {epoca}/{epocas} | Loss Política: {loss_pol_final:.3f} | "
            f"Loss Valor: {loss_val_final:.3f} | {time.time() - inicio:.1f}s",
            flush=True,
        )

    # Re-fixa aberturas ensinadas no final
    if conhecimento["aberturas"]:
        treinar_aberturas_supervisionado(modelo, optimizer, conhecimento["aberturas"], epocas=25)

    salvar_cerebro(modelo)
    conhecimento["geracao"] += 1
    conhecimento["partidas_treinadas"] += partidas_lidas
    salvar_conhecimento(conhecimento)

    return {
        "modo": "imitacao_pgn",
        "partidas_absorvidas": partidas_lidas,
        "posicoes_treinadas": n,
        "epocas": epocas,
        "loss_politica_final": round(loss_pol_final, 4),
        "loss_valor_final": round(loss_val_final, 4),
        "tempo_real_segundos": round(time.time() - inicio, 2),
        "geracao_atual": conhecimento["geracao"],
    }


def treinar_sparring_stockfish(
    horas_simuladas: float = 5.0,
    elo_stockfish: int = 1400,
) -> Dict[str, Any]:
    """Treina a rede neural jogando e aprendendo com o Stockfish como professor offline."""
    engine = _abrir_stockfish(elo=elo_stockfish)
    if engine is None:
        print(
            f"  [Aviso] stockfish.exe não encontrado em '{MOTOR_DIR}'. "
            "Rodando treino acelerado padrão (coloque stockfish.exe lá para sparring nível Mestre)."
        )
        return treinar_acelerado(horas_simuladas=horas_simuladas, foco="sem_stockfish")

    inicio = time.time()
    conhecimento = carregar_conhecimento()
    modelo = carregar_ou_criar_cerebro()
    optimizer = torch.optim.Adam(modelo.parameters(), lr=config.LEARNING_RATE)

    # Cada hora simulada = 12 partidas de sparring de alta qualidade contra o Stockfish
    num_partidas = max(4, int(horas_simuladas * 12))
    print(
        f"  [Sparring Stockfish Elo {elo_stockfish}] {num_partidas} partidas de treino "
        f"(Política + Cabeça de Valor) na {config.DEVICE.upper()}..."
    )

    lote_x: List[torch.Tensor] = []
    lote_p: List[int] = []
    lote_v: List[float] = []

    vitorias, empates, derrotas = 0, 0, 0
    intervalo = max(1, num_partidas // 10)

    try:
        for ep in range(1, num_partidas + 1):
            board = chess.Board()
            cor_ia = chess.WHITE if ep % 2 == 1 else chess.BLACK
            modelo.eval()

            for _passo in range(70):
                if board.is_game_over():
                    break

                if board.turn == cor_ia:
                    # Stockfish ensina o melhor lance tático + avaliação real da posição
                    info = engine.analyse(board, chess.engine.Limit(time=0.015))
                    pv = info.get("pv")
                    if pv:
                        lote_x.append(tabuleiro_para_tensor(board))
                        lote_p.append(lance_para_indice(pv[0]))
                        lote_v.append(_score_para_valor(info, board.turn))

                    lance_ia, _ = escolher_melhor_lance(
                        modelo, board, conhecimento, profundidade=2, usar_livro=True, tempo_max_seg=0.25
                    )
                    if lance_ia is None:
                        break
                    board.push(lance_ia)
                else:
                    res = engine.play(board, chess.engine.Limit(time=0.015))
                    if res.move is None:
                        break
                    board.push(res.move)

                if len(lote_x) >= 128:
                    _treinar_lote_supervisionado(modelo, optimizer, lote_x, lote_p, lote_v)
                    lote_x.clear()
                    lote_p.clear()
                    lote_v.clear()
                    modelo.eval()

            res_str = board.result() if board.is_game_over() else "1/2-1/2"
            if (res_str == "1-0" and cor_ia == chess.WHITE) or (res_str == "0-1" and cor_ia == chess.BLACK):
                vitorias += 1
            elif (res_str == "0-1" and cor_ia == chess.WHITE) or (res_str == "1-0" and cor_ia == chess.BLACK):
                derrotas += 1
            else:
                empates += 1

            if ep % intervalo == 0 or ep == num_partidas:
                print(
                    f"  [Sparring] {ep}/{num_partidas} | V:{vitorias} E:{empates} D:{derrotas} | "
                    f"{time.time() - inicio:.1f}s",
                    flush=True,
                )
    finally:
        engine.quit()

    if lote_x:
        _treinar_lote_supervisionado(modelo, optimizer, lote_x, lote_p, lote_v)

    if conhecimento["aberturas"]:
        treinar_aberturas_supervisionado(modelo, optimizer, conhecimento["aberturas"], epocas=30)

    salvar_cerebro(modelo)
    conhecimento["geracao"] += 1
    conhecimento["horas_simuladas_totais"] = round(
        conhecimento["horas_simuladas_totais"] + horas_simuladas, 2
    )
    conhecimento["partidas_treinadas"] += num_partidas
    salvar_conhecimento(conhecimento)

    return {
        "modo": "sparring_stockfish",
        "elo_professor": elo_stockfish,
        "partidas_sparring": num_partidas,
        "placar_sparring": {"vitorias": vitorias, "empates": empates, "derrotas": derrotas},
        "tempo_real_segundos": round(time.time() - inicio, 2),
        "geracao_atual": conhecimento["geracao"],
    }


def _treinar_lote_supervisionado(
    modelo: CerebroEmBranco,
    optimizer: torch.optim.Optimizer,
    lote_x: List[torch.Tensor],
    lote_p: List[int],
    lote_v: List[float],
) -> None:
    modelo.train()
    xs = torch.stack(lote_x).to(config.DEVICE)
    yp = torch.tensor(lote_p, dtype=torch.long, device=config.DEVICE)
    yv = torch.tensor(lote_v, dtype=torch.float32, device=config.DEVICE).unsqueeze(1)

    optimizer.zero_grad()
    logits, valor = modelo(xs)
    loss = F.cross_entropy(logits, yp) + 0.5 * F.mse_loss(valor, yv)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
    optimizer.step()


def calcular_recompensa_dinamica(
    board_antes: chess.Board,
    move: chess.Move,
    board_depois: chess.Board,
    pesos: Dict[str, float],
) -> float:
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
    if rei_inimigo is not None and chess.square_distance(move.to_square, rei_inimigo) <= 2:
        recompensa += pesos.get("ataque_rei", 0.0)
    if board_depois.is_attacked_by(board_depois.turn, move.to_square) and (
        board_depois.is_check() or board_antes.is_capture(move)
    ):
        recompensa += pesos.get("sacrificio_ativo", 0.0)
    return recompensa


def _mascara_lances_legais(board: chess.Board) -> torch.Tensor:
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
    profundidade: int = 3,
) -> Dict[str, Any]:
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
    if not lote_estados:
        return

    modelo.train()
    xs = torch.stack(lote_estados).to(config.DEVICE)
    logits, _ = modelo(xs)

    loss_total = torch.tensor(0.0, device=config.DEVICE)

    if ensina_legalidade and lote_mascaras:
        ys_mask = torch.stack(lote_mascaras).to(config.DEVICE)
        pos_weight = torch.full((4096,), 80.0, device=config.DEVICE)
        loss_leg = F.binary_cross_entropy_with_logits(logits, ys_mask, pos_weight=pos_weight)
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
    """Se stockfish.exe estiver instalado e foco incluir 'stockfish'/'mestre', usa Sparring; senão treino rápido."""
    if localizar_stockfish() and any(
        p in foco.lower() for p in ("stockfish", "mestre", "sparring", "forte", "gm")
    ):
        return treinar_sparring_stockfish(horas_simuladas=horas_simuladas, elo_stockfish=1500)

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

                idx, move_legal, eh_legal = _escolher_lance_bruto(modelo, board, epsilon=0.10)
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
                        modelo, optimizer, lote_estados, lote_mascaras, lote_acoes, lote_vantagens, ensina_legalidade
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
            print(
                f"  [Treino] {ep}/{episodios} ({pct_ep}%) | "
                f"Lances legais: {pct_leg:.1f}% | {time.time() - inicio:.1f}s",
                flush=True,
            )

        if ep % 400 == 0:
            salvar_cerebro(modelo)

    _atualizar_lote(
        modelo, optimizer, lote_estados, lote_mascaras, lote_acoes, lote_vantagens, ensina_legalidade
    )

    if pesos.get("ataque_rei", 0.0) > 0 or pesos.get("xeque_mate", 0.0) > 0:
        treinar_desafios_taticos(modelo, optimizer, epocas=15)

    loss_aberturas = 0.0
    if aberturas:
        loss_aberturas = treinar_aberturas_supervisionado(modelo, optimizer, aberturas, epocas=40)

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
    if modelo is None:
        modelo = carregar_ou_criar_cerebro()
    modelo.eval()
    conhecimento = carregar_conhecimento()
    aberturas = conhecimento["aberturas"]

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

    vitorias, empates, derrotas = 0, 0, 0
    capturas_feitas, xeques_dados = 0, 0

    for _ in range(num_partidas):
        board = chess.Board()
        for _passo in range(80):
            if board.is_game_over():
                break
            if board.turn == chess.WHITE:
                escolhido, _motivo = escolher_melhor_lance(
                    modelo, board, conhecimento, profundidade=2, usar_livro=True, tempo_max_seg=0.4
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

    taticas = rodar_desafios_taticos(modelo=modelo, profundidade=3)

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