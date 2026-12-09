"""Agente Treinador Ollama: conversa com você, pesquisa na web e ensina o cérebro em branco."""
import json
import re
from typing import Any, Dict, List

import requests

import config
from memoria import (
    adicionar_abertura,
    adicionar_regra,
    carregar_conhecimento,
    carregar_ultimo_teste,
    resetar_tudo,
)
from pesquisa_web import consultar_lichess_abertura, pesquisar_internet
from treinador import avaliar_ia, treinar_acelerado

SYSTEM_PROMPT = """Você é o Treinador Chefe de uma IA de Xadrez que começou com o CÉREBRO 100% EM BRANCO (não sabe nem as regras do xadrez, nem aberturas, nem estilo de jogo até você ensinar).

Você conversa em português do Brasil com o usuário e controla o treinamento da rede neural usando ações em JSON.
Quando precisar executar uma ação no cérebro da IA ou pesquisar na internet, inclua UM bloco JSON delimitado por ```acao ... ``` na sua resposta.

AÇÕES DISPONÍVEIS:
1. Pesquisar na internet (regras, aberturas, estilo de jogadores):
```acao
{"acao": "pesquisar_web", "consulta": "texto da busca", "lances_lichess": ["e2e4", "c7c5"]}
```
(lances_lichess é opcional; use para conferir lances reais de Grandes Mestres na API do Lichess)

2. Ensinar uma regra ou estilo ao cérebro (ativa pesos de recompensa):
Chaves válidas em "pesos": lance_legal, penalidade_lance_ilegal, captura, xeque, xeque_mate, ataque_rei, sacrificio_ativo, controle_centro, desenvolvimento, vitoria, derrota.
Exemplo para ensinar regras básicas:
```acao
{"acao": "ensinar_regra", "nome": "Regras basicas de movimento", "descricao": "Aprender lances legais e evitar movimentos ilegais", "pesos": {"lance_legal": 1.0, "penalidade_lance_ilegal": -1.5, "xeque_mate": 5.0, "vitoria": 3.0}}
```

3. Ensinar uma abertura ou defesa (a IA memoriza os lances UCI e o significado):
```acao
{"acao": "ensinar_abertura", "nome": "Abertura Italiana", "significado": "Desenvolver rapido controlando o centro e mirando f7", "lances_uci": ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4"]}
```

4. Treinar a IA acelerado (horas simuladas em poucos minutos) e rodar teste automático:
```acao
{"acao": "treinar_acelerado", "horas_simuladas": 2.0, "foco": "regras basicas"}
```

5. Apenas testar o cérebro agora sem treinar:
```acao
{"acao": "testar_ia", "num_partidas": 10}
```

6. Resetar o cérebro de volta para 100% em branco:
```acao
{"acao": "resetar_cerebro"}
```

REGRAS IMPORTANTES:
- Nunca invente resultados de testes: só relate números que vieram do sistema.
- Se o usuário pedir para aprender uma linha/abertura específica que você não tem certeza dos lances UCI, use `pesquisar_web` primeiro!
- Seja direto, claro e parceiro de projeto.
"""


def _chamar_ollama(mensagens: List[Dict[str, str]]) -> str:
    payload = {
        "model": config.OLLAMA_MODEL,
        "messages": mensagens,
        "stream": False,
        "options": {"temperature": 0.4},
    }
    try:
        resp = requests.post(config.OLLAMA_URL, json=payload, timeout=config.OLLAMA_TIMEOUT)
        resp.raise_for_status()
        return resp.json()["message"]["content"]
    except requests.exceptions.ConnectionError:
        return (
            "[Erro] Não consegui conectar ao Ollama em "
            f"{config.OLLAMA_URL}. Abra o Ollama no Windows e confira se o modelo "
            f"'{config.OLLAMA_MODEL}' está instalado (`ollama run {config.OLLAMA_MODEL}`)."
        )
    except Exception as exc:
        return f"[Erro ao falar com o Ollama]: {exc}"


def _extrair_acao(texto: str) -> Dict[str, Any] | None:
    match = re.search(r"```acao\s*(\{.*?\})\s*```", texto, re.DOTALL)
    if not match:
        match = re.search(r"```json\s*(\{.*?\})\s*```", texto, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(1))
    except json.JSONDecodeError:
        return None


class SessaoTreinador:
    def __init__(self) -> None:
        self.historico: List[Dict[str, str]] = [
            {"role": "system", "content": SYSTEM_PROMPT}
        ]

    def _contexto_atual(self) -> str:
        c = carregar_conhecimento()
        ultimo = carregar_ultimo_teste()
        resumo = {
            "geracao": c["geracao"],
            "horas_simuladas_totais": c["horas_simuladas_totais"],
            "regras_ensinadas": len(c["regras_ensinadas"]),
            "aberturas_ensinadas": list(c["aberturas"].keys()),
            "pesos_ativos": {k: v for k, v in c["pesos_recompensa"].items() if v != 0.0},
            "ultimo_teste": ultimo,
        }
        return f"[ESTADO ATUAL DO CÉREBRO]: {json.dumps(resumo, ensure_ascii=False)}"

    def enviar_mensagem(self, texto_usuario: str) -> str:
        self.historico.append(
            {
                "role": "user",
                "content": f"{self._contexto_atual()}\n\nUsuário: {texto_usuario}",
            }
        )
        resposta = _chamar_ollama(self.historico)
        self.historico.append({"role": "assistant", "content": resposta})

        acao = _extrair_acao(resposta)
        if not acao:
            return resposta

        resultado_acao = self._executar_acao(acao)

        # Devolve o resultado real para o Ollama explicar ao usuário (especialmente após testes!)
        self.historico.append(
            {
                "role": "user",
                "content": (
                    "[RESULTADO DO SISTEMA APÓS A AÇÃO]:\n"
                    f"{json.dumps(resultado_acao, ensure_ascii=False, indent=2)}\n\n"
                    "Explique para o usuário em português claro o que aconteceu, como a IA se saiu "
                    "nos números reais (se houve teste/treino) e qual o próximo passo sugerido."
                ),
            }
        )
        relatorio_final = _chamar_ollama(self.historico)
        self.historico.append({"role": "assistant", "content": relatorio_final})
        return relatorio_final

    def _executar_acao(self, acao: Dict[str, Any]) -> Dict[str, Any]:
        tipo = acao.get("acao", "")

        if tipo == "pesquisar_web":
            consulta = acao.get("consulta", "")
            print(f"\n[Sistema] Pesquisando na internet: '{consulta}'...")
            texto_web = pesquisar_internet(consulta)
            lichess = None
            if acao.get("lances_lichess"):
                print("[Sistema] Consultando API Lichess Masters...")
                lichess = consultar_lichess_abertura(acao["lances_lichess"])
            return {"web": texto_web, "lichess": lichess}

        if tipo == "ensinar_regra":
            nome = acao.get("nome", "Regra sem nome")
            desc = acao.get("descricao", "")
            pesos = acao.get("pesos", {})
            print(f"\n[Sistema] Gravando regra no cérebro: {nome}...")
            atualizado = adicionar_regra(nome, desc, pesos)
            return {
                "status": "regra_gravada",
                "nome": nome,
                "pesos_recompensa": atualizado["pesos_recompensa"],
            }

        if tipo == "ensinar_abertura":
            nome = acao.get("nome", "Abertura")
            sig = acao.get("significado", "")
            lances = acao.get("lances_uci", [])
            print(f"\n[Sistema] Salvando abertura '{nome}' ({len(lances)} lances)...")
            adicionar_abertura(nome, sig, lances)
            return {
                "status": "abertura_salva",
                "nome": nome,
                "lances_uci": lances,
            }

        if tipo == "treinar_acelerado":
            horas = float(acao.get("horas_simuladas", 1.0))
            foco = acao.get("foco", "geral")
            print(
                f"\n[Sistema] Iniciando treino acelerado ({horas}h simuladas | foco: {foco}) "
                f"em {config.DEVICE.upper()}..."
            )
            return treinar_acelerado(horas_simuladas=horas, foco=foco)

        if tipo == "testar_ia":
            n = int(acao.get("num_partidas", 10))
            print(f"\n[Sistema] Rodando bateria de teste ({n} partidas)...")
            return avaliar_ia(num_partidas=n)

        if tipo == "resetar_cerebro":
            print("\n[Sistema] Resetando cérebro para 100% em branco...")
            resetar_tudo()
            return {"status": "cerebro_resetado_em_branco"}

        return {"erro": f"Ação desconhecida: {tipo}"}
