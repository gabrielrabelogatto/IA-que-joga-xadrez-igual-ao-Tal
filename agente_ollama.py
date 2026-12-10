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

CHAVES_PESO_VALIDAS = (
    "lance_legal",
    "penalidade_lance_ilegal",
    "captura",
    "xeque",
    "xeque_mate",
    "ataque_rei",
    "sacrificio_ativo",
    "controle_centro",
    "desenvolvimento",
    "vitoria",
    "derrota",
)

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
        "escoc", "benoni", "londres", "inglesa", "ataque",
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


def _extrair_nome_abertura(trecho: str) -> str:
    """Extrai o nome limpo de abertura/gambito/defesa/ataque sem cortar errado."""
    m = re.search(
        r"\b((?:abertura|defesa|gambito|ataque|siciliana)\s+[a-záéíóúâêôãõç0-9\-\s]{2,45}?)"
        r"(?=\s+(?:no cérebro|no cerebro|com os lances|com lances|lances|\(|:|;|$))",
        trecho,
        flags=re.IGNORECASE,
    )
    if m:
        return m.group(1).strip(" .,:;")
    return "Abertura Ensinada"


def _extrair_pesos_do_texto(texto: str) -> Dict[str, float]:
    """Extrai pares como 'ataque_rei (7.0)' ou 'ataque_rei: 7.0' do texto do usuário."""
    pesos: Dict[str, float] = {}
    for chave in CHAVES_PESO_VALIDAS:
        m = re.search(
            rf"\b{chave}\b\s*(?:\(|:|=)?\s*(-?\d+(?:[.,]\d+)?)\)?",
            texto,
            flags=re.IGNORECASE,
        )
        if m:
            pesos[chave] = float(m.group(1).replace(",", "."))
    return pesos


def _inferir_acoes_em_lote(texto_usuario: str) -> List[Dict[str, Any]]:
    """Extrai uma ou múltiplas ações (aberturas + regras) direto do texto do usuário."""
    acoes: List[Dict[str, Any]] = []
    texto = texto_usuario.strip()
    texto_low = texto.lower()

    # 1) Múltiplas linhas/blocos de aberturas com lances UCI no mesmo prompt (separados por ';' ou quebra de linha)
    segmentos = [s.strip() for s in re.split(r"[;\n]+", texto) if s.strip()]
    for seg in segmentos:
        lances_uci = re.findall(r"\b([a-h][1-8][a-h][1-8][qrbn]?)\b", seg.lower())
        if lances_uci and any(
            p in seg.lower()
            for p in (
                "abertura", "defesa", "gambito", "ataque", "siciliana",
                "linha", "grav", "salv", "ensin",
            )
        ):
            nome = _extrair_nome_abertura(seg)
            acoes.append(
                {
                    "acao": "ensinar_abertura",
                    "nome": nome,
                    "significado": seg[:220],
                    "lances_uci": lances_uci,
                }
            )

    # 2) Regras/pesos explícitos no texto (ex: "ataque_rei (7.0) sacrificio_ativo (6.0)")
    pesos = _extrair_pesos_do_texto(texto)
    if pesos and any(
        p in texto_low for p in ("regra", "estilo", "tal", "peso", "ensin", "aplica", "grav")
    ):
        m_regra = re.search(
            r"(?:regra|estilo)\s+([a-záéíóúâêôãõç0-9\s\-]{3,45}?)(?=\s*[:\(,;]|\s+com\s+|\s+dê\s+|$)",
            texto,
            flags=re.IGNORECASE,
        )
        nome_regra = m_regra.group(1).strip(" .,:;") if m_regra else "DNA Mikhail Tal"
        acoes.append(
            {
                "acao": "ensinar_regra",
                "nome": nome_regra,
                "descricao": texto[:300],
                "pesos": pesos,
            }
        )

    if acoes:
        return acoes

    # 3) Pedido explícito de treino
    if any(p in texto_low for p in ("trein", "exerc")) and not any(
        p in texto_low for p in ("não trein", "nao trein", "sem trein", "só test", "so test")
    ):
        m_horas = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:h|hora|horas)\b", texto_low)
        if not m_horas:
            m_horas = re.search(r"(\d+(?:[.,]\d+)?)", texto_low)
        horas = float(m_horas.group(1).replace(",", ".")) if m_horas else 1.0
        return [
            {
                "acao": "treinar_acelerado",
                "horas_simuladas": horas,
                "foco": texto[:80],
            }
        ]

    # 4) Pedido explícito de teste
    if any(p in texto_low for p in ("testa", "teste", "avalia", "avaliar")):
        return [{"acao": "testar_ia", "num_partidas": 10}]

    # 5) Pedido explícito de pesquisa na web
    if any(p in texto_low for p in ("pesquis", "busca na", "procura na")):
        return [{"acao": "pesquisar_web", "consulta": texto, "lances_lichess": []}]

    # 6) Pedido explícito de reset
    if any(p in texto_low for p in ("reset", "zerar o cerebro", "zerar o cérebro")):
        return [{"acao": "resetar_cerebro"}]

    return []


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

        # Primeiro verifica se o usuário mandou um lote explícito (várias aberturas / pesos / treino)
        acoes_lote = _inferir_acoes_em_lote(texto_usuario)
        if len(acoes_lote) > 1 or (
            len(acoes_lote) == 1
            and acoes_lote[0]["acao"] in ("ensinar_abertura", "ensinar_regra")
        ):
            resultados = [self._executar_acao(a) for a in acoes_lote]
            resultado_acao: Dict[str, Any] = (
                {"acoes_executadas": resultados} if len(resultados) > 1 else resultados[0]
            )
        else:
            resposta = _chamar_ollama(self.historico)
            acao = _extrair_acao(resposta)

            if not acao:
                if acoes_lote:
                    acao = acoes_lote[0]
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