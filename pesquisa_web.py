"""Ferramentas de pesquisa na internet para o Ollama ensinar a IA sem alucinar."""
import warnings
from typing import Any, Dict, List

import chess
import requests

import config

DDGS = None
try:
    from ddgs import DDGS  # Pacote atual (substituiu duckduckgo-search)
except ImportError:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            from duckduckgo_search import DDGS
    except ImportError:
        DDGS = None


def pesquisar_internet(consulta: str, max_resultados: int = 4) -> str:
    """Busca teoria, regras ou ideias de xadrez na web via DuckDuckGo (ddgs)."""
    if DDGS is None:
        return (
            "[Aviso] Biblioteca de busca não instalada. "
            "Execute no terminal: pip install ddgs"
        )
    try:
        resultados: List[str] = []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            with DDGS() as ddgs:
                for item in ddgs.text(consulta, max_results=max_resultados):
                    titulo = item.get("title", "")
                    corpo = item.get("body", "")
                    href = item.get("href", "")
                    resultados.append(f"- {titulo}: {corpo} ({href})")
        if not resultados:
            return "Nenhum resultado encontrado na web para essa consulta."
        return "\n".join(resultados)
    except Exception as exc:
        return f"[Erro na busca web]: {exc}"


def consultar_lichess_abertura(lances_uci: List[str] | None = None) -> Dict[str, Any]:
    """Consulta a API pública do Lichess Masters Explorer para obter lances reais de GM."""
    board = chess.Board()
    if lances_uci:
        for uci in lances_uci:
            try:
                move = chess.Move.from_uci(uci)
                if move in board.legal_moves:
                    board.push(move)
            except ValueError:
                continue

    url = "https://explorer.lichess.ovh/masters"
    params = {"fen": board.fen(), "topGames": 0, "recentGames": 0}
    headers = {"User-Agent": config.USER_AGENT}
    try:
        resp = requests.get(url, params=params, headers=headers, timeout=15)
        resp.raise_for_status()
        data = resp.json()
        abertura = data.get("opening") or {}
        proximos = []
        for mv in data.get("moves", [])[:5]:
            total = mv.get("white", 0) + mv.get("draws", 0) + mv.get("black", 0)
            proximos.append(
                {
                    "uci": mv.get("uci"),
                    "san": mv.get("san"),
                    "partidas_gm": total,
                }
            )
        return {
            "fen": board.fen(),
            "abertura_detectada": abertura.get("name", "Posição inicial / desconhecida"),
            "eco": abertura.get("eco", ""),
            "proximos_lances_gm": proximos,
        }
    except Exception as exc:
        return {"erro": f"Falha ao consultar Lichess Explorer: {exc}"}