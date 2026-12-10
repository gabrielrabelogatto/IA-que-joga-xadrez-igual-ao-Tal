"""Ponto de entrada v3: Chat Ollama + Sparring Stockfish + Treino por PGN."""
import json

import chess

import config
from agente_ollama import SessaoTreinador
from buscador import escolher_melhor_lance
from cerebro import carregar_ou_criar_cerebro
from memoria import carregar_conhecimento, resetar_tudo
from treinador import (
    avaliar_ia,
    listar_pgns,
    localizar_stockfish,
    rodar_desafios_taticos,
    treinar_acelerado,
    treinar_com_pgn,
    treinar_sparring_stockfish,
)


def mostrar_banner() -> None:
    c = carregar_conhecimento()
    sf = "ATIVO" if localizar_stockfish() else "não encontrado (coloque em motor/stockfish.exe)"
    pgns = len(listar_pgns())
    print("=" * 70)
    print("  XADREZ IA BETA v3 — MAGO DE RIGA + PGN + SPARRING STOCKFISH")
    print("=" * 70)
    print(f"  Modelo Treinador : {config.OLLAMA_MODEL} (Ollama)")
    print(f"  Dispositivo      : {config.DEVICE.upper()}")
    print(f"  Geração Atual    : {c['geracao']} | Aberturas: {len(c['aberturas'])}")
    print(f"  Stockfish Treino : {sf}")
    print(f"  Arquivos PGN     : {pgns} encontrado(s) em pgns/")
    print("-" * 70)
    print("  Comandos: /pgn | /sparring 5 | /treinar 10 | /testar | /desafios | /jogar | /sair")
    print("  Ou converse normalmente com o Ollama para ensinar sua IA!")
    print("=" * 70)


def jogar_contra_ia() -> None:
    modelo = carregar_ou_criar_cerebro()
    modelo.eval()
    conhecimento = carregar_conhecimento()
    board = chess.Board()

    print("\n[Partida contra a IA] Você joga de Pretas (digite lances em UCI, ex: e7e5, ou 'sair').")
    while not board.is_game_over():
        if board.turn == chess.WHITE:
            lance, motivo = escolher_melhor_lance(modelo, board, conhecimento, profundidade=3)
            if lance is None:
                break
            print(f"\nIA (Brancas) joga: {lance.uci()}  [{motivo}]")
            board.push(lance)
            print(board)
        else:
            jogada = input("\nSeu lance (Pretas, ex: e7e5) > ").strip().lower()
            if jogada == "sair":
                print("Partida encerrada.")
                return
            try:
                mv = chess.Move.from_uci(jogada)
            except ValueError:
                print("Formato inválido. Use 4 caracteres como e7e5 ou g8f6.")
                continue
            if mv not in board.legal_moves:
                print("Lance ilegal nessa posição. Tente outro.")
                continue
            board.push(mv)

    print(f"\nFim de jogo! Resultado: {board.result()}")


def main() -> None:
    mostrar_banner()
    sessao = SessaoTreinador()

    while True:
        try:
            entrada = input("\nVocê > ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nEncerrando sessão.")
            break

        if not entrada:
            continue

        low = entrada.lower()

        if low == "/sair":
            print("Até mais! O cérebro foi salvo automaticamente.")
            break

        if low == "/status":
            print(json.dumps(carregar_conhecimento(), ensure_ascii=False, indent=2))
            continue

        if low == "/reset":
            resetar_tudo()
            print("[Sistema] Cérebro resetado para 100% em branco.")
            continue

        if low == "/testar":
            res = avaliar_ia(num_partidas=10)
            print("\n[Resultado direto do teste]:")
            print(json.dumps(res, ensure_ascii=False, indent=2))
            continue

        if low == "/desafios":
            res = rodar_desafios_taticos(profundidade=3)
            print("\n[Desafios Táticos Estilo Tal]:")
            print(json.dumps(res, ensure_ascii=False, indent=2))
            continue

        if low == "/jogar":
            jogar_contra_ia()
            continue

        if low.startswith("/pgn"):
            partes = low.split()
            epocas = int(partes[1]) if len(partes) > 1 else 4
            usar_sf = localizar_stockfish() is not None
            res = treinar_com_pgn(epocas=epocas, max_partidas=3000, usar_stockfish_avaliador=usar_sf)
            print("\n[Resultado do Treino por PGN]:")
            print(json.dumps(res, ensure_ascii=False, indent=2))
            continue

        if low.startswith("/sparring"):
            partes = low.split()
            horas = float(partes[1]) if len(partes) > 1 else 5.0
            elo = int(partes[2]) if len(partes) > 2 else 1500
            res = treinar_sparring_stockfish(horas_simuladas=horas, elo_stockfish=elo)
            print("\n[Resultado do Sparring com Stockfish]:")
            print(json.dumps(res, ensure_ascii=False, indent=2))
            continue

        if low.startswith("/treinar"):
            partes = low.split()
            horas = float(partes[1]) if len(partes) > 1 else 1.0
            res = treinar_acelerado(horas_simuladas=horas, foco="manual")
            print("\n[Resultado direto do treino + teste]:")
            print(json.dumps(res, ensure_ascii=False, indent=2))
            continue

        resposta = sessao.enviar_mensagem(entrada)
        print(f"\nOllama (Treinador) >\n{resposta}")


if __name__ == "__main__":
    main()
