"""Gerencia o conhecimento aprendido pela IA (inicia 100% em branco)."""
import json
import os
from datetime import datetime
from typing import Any, Dict, List

import config

CONHECIMENTO_INICIAL: Dict[str, Any] = {
    "geracao": 0,
    "horas_simuladas_totais": 0.0,
    "partidas_treinadas": 0,
    "regras_ensinadas": [],
    "pesos_recompensa": {
        "lance_legal": 0.0,
        "penalidade_lance_ilegal": 0.0,
        "captura": 0.0,
        "xeque": 0.0,
        "xeque_mate": 0.0,
        "ataque_rei": 0.0,
        "sacrificio_ativo": 0.0,
        "controle_centro": 0.0,
        "desenvolvimento": 0.0,
        "vitoria": 0.0,
        "derrota": 0.0,
    },
    "aberturas": {},
    "notas_professor": [],
}


def garantir_pastas() -> None:
    os.makedirs(config.MEMORIA_DIR, exist_ok=True)
    os.makedirs(config.MODELOS_DIR, exist_ok=True)


def carregar_conhecimento() -> Dict[str, Any]:
    garantir_pastas()
    if not os.path.exists(config.CONHECIMENTO_PATH):
        salvar_conhecimento(CONHECIMENTO_INICIAL)
        return json.loads(json.dumps(CONHECIMENTO_INICIAL))
    with open(config.CONHECIMENTO_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def salvar_conhecimento(dados: Dict[str, Any]) -> None:
    garantir_pastas()
    with open(config.CONHECIMENTO_PATH, "w", encoding="utf-8") as f:
        json.dump(dados, f, ensure_ascii=False, indent=2)


def resetar_tudo() -> Dict[str, Any]:
    """Apaga conhecimento, histórico de testes e pesos da rede neural."""
    garantir_pastas()
    novo = json.loads(json.dumps(CONHECIMENTO_INICIAL))
    salvar_conhecimento(novo)
    if os.path.exists(config.MODELO_PATH):
        os.remove(config.MODELO_PATH)
    if os.path.exists(config.HISTORICO_TESTES_PATH):
        os.remove(config.HISTORICO_TESTES_PATH)
    return novo


def adicionar_regra(
    nome: str,
    descricao: str,
    pesos: Dict[str, float] | None = None,
) -> Dict[str, Any]:
    dados = carregar_conhecimento()
    dados["regras_ensinadas"].append(
        {
            "nome": nome,
            "descricao": descricao,
            "data": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }
    )
    if pesos:
        for chave, valor in pesos.items():
            if chave in dados["pesos_recompensa"]:
                dados["pesos_recompensa"][chave] = float(valor)
    salvar_conhecimento(dados)
    return dados


def adicionar_abertura(
    nome: str,
    significado: str,
    lances_uci: List[str],
    lado: str = "ambos",
) -> Dict[str, Any]:
    dados = carregar_conhecimento()
    dados["aberturas"][nome] = {
        "significado": significado,
        "lances_uci": lances_uci,
        "lado": lado,
        "aprendida_em": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    salvar_conhecimento(dados)
    return dados


def registrar_teste(relatorio: Dict[str, Any]) -> None:
    garantir_pastas()
    historico: List[Dict[str, Any]] = []
    if os.path.exists(config.HISTORICO_TESTES_PATH):
        with open(config.HISTORICO_TESTES_PATH, "r", encoding="utf-8") as f:
            historico = json.load(f)
    relatorio["data"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    historico.append(relatorio)
    with open(config.HISTORICO_TESTES_PATH, "w", encoding="utf-8") as f:
        json.dump(historico[-50:], f, ensure_ascii=False, indent=2)


def carregar_ultimo_teste() -> Dict[str, Any] | None:
    if not os.path.exists(config.HISTORICO_TESTES_PATH):
        return None
    with open(config.HISTORICO_TESTES_PATH, "r", encoding="utf-8") as f:
        historico = json.load(f)
    return historico[-1] if historico else None
