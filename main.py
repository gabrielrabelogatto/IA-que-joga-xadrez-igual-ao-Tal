"""Ponto de entrada v2: Chat com Ollama + Busca de Variantes + Desafios Táticos."""
import json

import chess

import config
from agente_ollama import SessaoTreinador
from buscador import escolher_melhor_lance
from cerebro import carregar_ou_criar_cerebro
from memoria import carregar_conhecimento, resetar_tudo
from treinador import avaliar_ia, rodar_desafios_taticos, treinar_acelerado


def mostrar_banner() -> None:
    c = carregar_conhecimento()
    print("=" * 68)
    print("  XADREZ IA BETA v2 — BUSCA ALFA-BETA + DESAFIOS TÁTICOS")
    print("=" * 68)
    print(f"  Modelo Treinador : {config.OLLAMA_MODEL} (Ollama)")
    print(f"  Dispositivo      : {config.DEVICE.upper()}")
    print(f"  Geração Atual    : {c['geracao']}")
    print(f"  Regras Ensinadas : {len(c['regras_ensinadas'])}")
    print(f"  Aberturas        : {len(c['aberturas'])}")
    print("-" * 68)
    print("  Comandos: /status | /testar | /desafios | /jogar | /treinar 10 | /sair")
    print("  Ou converse normalmente com o Ollama para ensinar sua IA!")
    print("=" * 68)


def jogar_contra_ia() -> None:
    """Permite jogar uma partida rápida no terminal contra a sua própria IA."""
    modelo = carregar_ou_criar_cerebro()
    modelo.eval()
    conhecimento = carregar_conhecimento()
    board = chess.Board()

    print("\n[Partida contra a IA] Você joga de Pretas (digite lances em UCI, ex: e7e5, ou 'sair').")
    while not board.is_game_over():
        if board.turn == chess.WHITE:
            lance, motivo = escolher_melhor_lance(modelo, board, conhecimento, profundidade=2)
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

        if entrada.lower() == "/sair":
            print("Até mais! O cérebro foi salvo automaticamente.")
            break

        if entrada.lower() == "/status":
            print(json.dumps(carregar_conhecimento(), ensure_ascii=False, indent=2))
            continue

        if entrada.lower() == "/reset":
            resetar_tudo()
            print("[Sistema] Cérebro resetado para 100% em branco.")
            continue

        if entrada.lower() == "/testar":
            res = avaliar_ia(num_partidas=10)
            print("\n[Resultado direto do teste v2]:")
            print(json.dumps(res, ensure_ascii=False, indent=2))
            continue

        if entrada.lower() == "/desafios":
            res = rodar_desafios_taticos(profundidade=2)
            print("\n[Desafios Táticos Estilo Tal]:")
            print(json.dumps(res, ensure_ascii=False, indent=2))
            continue

        if entrada.lower() == "/jogar":
            jogar_contra_ia()
            continue

        if entrada.lower().startswith("/treinar"):
            partes = entrada.split()
            horas = float(partes[1]) if len(partes) > 1 else 1.0
            res = treinar_acelerado(horas_simuladas=horas, foco="manual")
            print("\n[Resultado direto do treino + teste v2]:")
            print(json.dumps(res, ensure_ascii=False, indent=2))
            continue

        resposta = sessao.enviar_mensagem(entrada)
        print(f"\nOllama (Treinador) >\n{resposta}")


if __name__ == "__main__":
    main()