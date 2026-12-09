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

SYSTEM_PROMPT = """Você é o Treinador Chefe de uma IA de Xadrez que começou com o cérebro 100% em branco.
Converse naturalmente em português do Brasil com o usuário.

REGRA DE OURO:
- Se o usuário apenas cumprimentar ("oi", "opa", "olá", "tudo bem") ou só conversar/tirar dúvidas, responda APENAS em texto normal. NÃO gere JSON.
- Só gere UM bloco JSON com `"acao"` quando o usuário PEDIR EXPLICITAMENTE para: pesquisar algo na internet, ensinar uma regra, ensinar uma abertura, treinar a IA, testar a IA ou resetar o cérebro.
- NUNCA invente resultados de treino ou teste (como vitórias, derrotas ou porcentagens). Quem treina e devolve os números reais é o sistema em Python.

AÇÕES VÁLIDAS (use ```acao ... ``` quando for executar):
- Pesquisar na web: {"acao": "pesquisar_web", "consulta": "...", "lances_lichess": []}
- Ensinar regra/estilo: {"acao": "ensinar_regra", "nome": "...", "descricao": "...", "pesos": {"lance_legal": 1.0, "penalidade_lance_ilegal": -1.5}}
  (chaves válidas em pesos: lance_legal, penalidade_lance_ilegal, captura, xeque, xeque_mate, ataque_rei, sacrificio_ativo, controle_centro, desenvolvimento, vitoria, derrota)
- Ensinar abertura: {"acao": "ensinar_abertura", "nome": "...", "significado": "...", "lances_uci": ["e2e4", "e7e5"]}
- Treinar acelerado: {"acao": "treinar_acelerado", "horas_simuladas": 15.0, "foco": "..."}
- Testar IA: {"acao": "testar_ia", "num_partidas": 10}
- Resetar cérebro: {"acao": "resetar_cerebro"}
"""

GATILHOS_ACAO = {
    "pesquisar_web": (
        "pesquis", "busc", "procur", "internet", "web", "google", "lichess",
        "olha na net", "ve na net", "vê na net", "descubr",
    ),
    "ensinar_regra": (
        "ensin", "regra", "aplica", "adiciona", "coloca", "implanta",
        "estilo", "peso", "recompensa", "valoriz", "aprend",
    ),
    "ensinar_abertura": (
        "abertura", "defesa", "gambito", "linha", "variante", "siciliana",
        "italiana", "espanhola", "francesa", "caro", "india", "índia",
        "ensin", "aprend", "grav", "salv",
    ),
    "treinar_acelerado": (
        "trein", "exerc", "hora", "minut", "simul", "pratic", "evolu",
    ),
    "testar_ia": (
        "test", "avali", "como ele", "desempenho", "joga", "partid",
    ),
    "resetar_cerebro": (
        "reset", "apag", "zerar", "limpar", "recomec", "recomeç",
    ),
}


def _acao_autorizada(tipo_acao: str, texto_usuario: str) -> bool:
    """Impede que o modelo local dispare ferramentas sem o usuário ter pedido."""
    texto = texto_usuario.lower().strip()
    gatilhos = GATILHOS_ACAO.get(tipo_acao, ())
    return any(palavra in texto for palavra in gatilhos)


def _inferir_acao_por_texto(texto_usuario: str) -> Dict[str, Any] | None:
    """Garante execução real mesmo quando o modelo 3B esquece de emitir o JSON."""
    texto = texto_usuario.lower().strip()

    # 1) Pedido explícito de gravar/ensinar abertura com lances UCI no texto
    lances_uci = re.findall(r"\b([a-h][1-8][a-h][1-8][qrbn]?)\b", texto)
    if lances_uci and any(
        p in texto for p in ("abertura", "defesa", "gambito", "linha", "grav", "salv", "ensin")
    ):
        m_nome = re.search(
            r"(?:a|da|sobre a|sobre o)\s+((?:abertura|defesa|gambito)\s+[a-záéíóúâêôãõç\s]{2,35})",
            texto_usuario,
            flags=re.IGNORECASE,
        )
        nome = m_nome.group(1).strip(" .,") if m_nome else "Abertura Ensinada"
        return {
            "acao": "ensinar_abertura",
            "nome": nome,
            "significado": f"Sequência ensinada pelo treinador: {' '.join(lances_uci)}",
            "lances_uci": lances_uci,
        }

    # 2) Pedido explícito de treino (ex: "treina ele por 15 horas")
    if any(p in texto for p in ("trein", "exerc")) and not any(
        p in texto for p in ("não trein", "nao trein", "sem trein", "só test", "so test")
    ):
        m_horas = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:h|hora|horas)\b", texto)
        if not m_horas:
            m_horas = re.search(r"(\d+(?:[.,]\d+)?)", texto)
        horas = float(m_horas.group(1).replace(",", ".")) if m_horas else 1.0
        return {
            "acao": "treinar_acelerado",
            "horas_simuladas": horas,
            "foco": texto_usuario.strip()[:80],
        }

    # 3) Pedido explícito de teste
    if any(p in texto for p in ("testa", "teste", "avalia", "avaliar")):
        return {"acao": "testar_ia", "num_partidas": 10}

    # 4) Pedido explícito de pesquisa na web
    if any(p in texto for p in ("pesquis", "busca na", "procura na")):
        return {"acao": "pesquisar_web", "consulta": texto_usuario.strip(), "lances_lichess": []}

    # 5) Pedido explícito de reset
    if any(p in texto for p in ("reset", "zerar o cerebro", "zerar o cérebro")):
        return {"acao": "resetar_cerebro"}

    return None


def _limpar_blocos_acao(texto: str) -> str:
    """Remove blocos ```acao```/```json``` ou JSON bruto vazado em respostas de conversa."""
    limpo = re.sub(r"```(?:acao|json)?\s*\{.*?\}\s*```", "", texto, flags=re.DOTALL)
    limpo = re.sub(r'\{\s*"acao"\s*:.*\}', "", limpo, flags=re.DOTALL)
    return limpo.strip()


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
    """Extrai JSON de ação tanto dentro de ```acao/json``` quanto em JSON puro."""
    decoder = json.JSONDecoder()

    fenced = re.search(r"```(?:acao|json)?\s*(\{.*\})\s*```", texto, re.DOTALL)
    if fenced:
        try:
            obj, _ = decoder.raw_decode(fenced.group(1).lstrip())
            if isinstance(obj, dict) and "acao" in obj:
                return obj
        except json.JSONDecodeError:
            pass

    for match in re.finditer(r"\{", texto):
        trecho = texto[match.start():]
        try:
            obj, _ = decoder.raw_decode(trecho)
            if isinstance(obj, dict) and "acao" in obj:
                return obj
        except json.JSONDecodeError:
            continue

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
        acao = _extrair_acao(resposta)

        if not acao:
            acao_forcada = _inferir_acao_por_texto(texto_usuario)
            if acao_forcada:
                acao = acao_forcada
            else:
                self.historico.append({"role": "assistant", "content": resposta})
                return resposta

        tipo_acao = acao.get("acao", "")
        if not _acao_autorizada(tipo_acao, texto_usuario):
            texto_limpo = _limpar_blocos_acao(resposta)
            if not texto_limpo:
                texto_limpo = (
                    "Opa! Tudo pronto por aqui. O cérebro da IA está esperando suas "
                    "instruções — quer fazer um teste a frio, ensinar as regras básicas "
                    "ou pesquisar alguma abertura?"
                )
            self.historico.append({"role": "assistant", "content": texto_limpo})
            return texto_limpo

        resultado_acao = self._executar_acao(acao)

        self.historico.append(
            {
                "role": "user",
                "content": (
                    "[RESULTADO REAL DO SISTEMA APÓS A AÇÃO]:\n"
                    f"{json.dumps(resultado_acao, ensure_ascii=False, indent=2)}\n\n"
                    "Explique para o usuário em português claro APENAS com base nos números reais acima "
                    "o que aconteceu, como a IA se saiu e qual o próximo passo sugerido. "
                    "Não gere nenhum JSON nesta resposta."
                ),
            }
        )
        relatorio_final = _limpar_blocos_acao(_chamar_ollama(self.historico))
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