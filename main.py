"""Ponto de entrada: abre o Chat com o Ollama para ensinar e treinar a IA do zero."""
import json

import config
from agente_ollama import SessaoTreinador
from memoria import carregar_conhecimento, resetar_tudo
from treinador import avaliar_ia, treinar_acelerado


def mostrar_banner() -> None:
    c = carregar_conhecimento()
    print("=" * 64)
    print("  XADREZ IA BETA v1 — CÉREBRO 100% EM BRANCO (TABULA RASA)")
    print("=" * 64)
    print(f"  Modelo Treinador : {config.OLLAMA_MODEL} (Ollama)")
    print(f"  Dispositivo      : {config.DEVICE.upper()}")
    print(f"  Geração Atual    : {c['geracao']}")
    print(f"  Regras Ensinadas : {len(c['regras_ensinadas'])}")
    print(f"  Aberturas        : {len(c['aberturas'])}")
    print("-" * 64)
    print("  Comandos rápidos: /status | /testar | /treinar 1 | /reset | /sair")
    print("  Ou converse normalmente com o Ollama para ensinar sua IA!")
    print("=" * 64)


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
            print("\n[Resultado direto do teste]:")
            print(json.dumps(res, ensure_ascii=False, indent=2))
            continue

        if entrada.lower().startswith("/treinar"):
            partes = entrada.split()
            horas = float(partes[1]) if len(partes) > 1 else 1.0
            res = treinar_acelerado(horas_simuladas=horas, foco="manual")
            print("\n[Resultado direto do treino + teste]:")
            print(json.dumps(res, ensure_ascii=False, indent=2))
            continue

        resposta = sessao.enviar_mensagem(entrada)
        print(f"\nOllama (Treinador) >\n{resposta}")


if __name__ == "__main__":
    main()
