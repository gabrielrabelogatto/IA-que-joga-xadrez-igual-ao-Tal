"""Jogador Autônomo para o Xadrez do Roblox (CHECKMATE!) — Ativado por F6.

Usa DPI-Awareness + SendInput nativo do Windows (MOUSEEVENTF_MOVE | ABSOLUTE +
LEFTDOWN/LEFTUP) com verificação automática se a peça realmente se moveu no
tabuleiro (e fallback para arrastar-e-soltar se o clique simples falhar).

Dependências:
    pip install mss opencv-python pyautogui keyboard
"""
import ctypes
import sys
import time
from typing import Dict, List, Optional, Tuple

import chess
import cv2
import numpy as np

if sys.platform == "win32":
    import ctypes.wintypes

    # Garante coordenadas 1:1 entre a captura de tela (mss) e o mouse no Windows 10/11
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass

try:
    import keyboard
except ImportError:
    keyboard = None

try:
    import mss
except ImportError:
    mss = None

try:
    import pyautogui
    pyautogui.FAILSAFE = True
except ImportError:
    pyautogui = None

from buscador import escolher_melhor_lance
from cerebro import carregar_ou_criar_cerebro
from memoria import carregar_conhecimento

PROFUNDIDADE_BUSCA = 3
INTERVALO_VERIFICACAO_SEG = 0.35

# --- Estruturas nativas do Windows SendInput (hardware-level para Roblox) ---
if sys.platform == "win32":
    class _MOUSEINPUT(ctypes.Structure):
        _fields_ = [
            ("dx", ctypes.c_long),
            ("dy", ctypes.c_long),
            ("mouseData", ctypes.c_ulong),
            ("dwFlags", ctypes.c_ulong),
            ("time", ctypes.c_ulong),
            ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
        ]

    class _INPUT_UNION(ctypes.Union):
        _fields_ = [("mi", _MOUSEINPUT)]

    class _INPUT(ctypes.Structure):
        _fields_ = [("type", ctypes.c_ulong), ("union", _INPUT_UNION)]

    _INPUT_MOUSE = 0
    _MOUSEEVENTF_MOVE = 0x0001
    _MOUSEEVENTF_LEFTDOWN = 0x0002
    _MOUSEEVENTF_LEFTUP = 0x0004
    _MOUSEEVENTF_ABSOLUTE = 0x8000

    _SM_CXSCREEN = 0
    _SM_CYSCREEN = 1

    def _enviar_mouse_win(flags: int, dx: int = 0, dy: int = 0) -> None:
        extra = ctypes.c_ulong(0)
        inp = _INPUT(
            type=_INPUT_MOUSE,
            union=_INPUT_UNION(
                mi=_MOUSEINPUT(dx, dy, 0, flags, 0, ctypes.pointer(extra))
            ),
        )
        ctypes.windll.user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(_INPUT))

    def _pixel_para_absoluto(x: int, y: int) -> Tuple[int, int]:
        largura = max(1, ctypes.windll.user32.GetSystemMetrics(_SM_CXSCREEN) - 1)
        altura = max(1, ctypes.windll.user32.GetSystemMetrics(_SM_CYSCREEN) - 1)
        ax = int(round(x * 65535.0 / largura))
        ay = int(round(y * 65535.0 / altura))
        return ax, ay

    def _pos_cursor_atual() -> Tuple[int, int]:
        pt = ctypes.wintypes.POINT()
        ctypes.windll.user32.GetCursorPos(ctypes.byref(pt))
        return pt.x, pt.y


def _mover_mouse_suave(x_dest: int, y_dest: int, duracao: float = 0.20) -> None:
    """Move o cursor suavemente via SendInput ABSOLUTE (atualiza o hover do Roblox)."""
    if sys.platform == "win32":
        x_ini, y_ini = _pos_cursor_atual()
        passos = max(10, int(duracao / 0.015))
        for i in range(1, passos + 1):
            t = i / float(passos)
            nx = int(x_ini + (x_dest - x_ini) * t)
            ny = int(y_ini + (y_dest - y_ini) * t)
            ax, ay = _pixel_para_absoluto(nx, ny)
            _enviar_mouse_win(_MOUSEEVENTF_MOVE | _MOUSEEVENTF_ABSOLUTE, ax, ay)
            time.sleep(duracao / passos)
        # Micro-movimento relativo de 1px para acordar o listener de mouse do Roblox
        _enviar_mouse_win(_MOUSEEVENTF_MOVE, 1, 0)
        time.sleep(0.015)
        _enviar_mouse_win(_MOUSEEVENTF_MOVE, -1, 0)
    elif pyautogui is not None:
        pyautogui.moveTo(x_dest, y_dest, duration=duracao)


def _clique_sendinput(x: int, y: int, segurar_seg: float = 0.11) -> None:
    """Envia clique esquerdo via SendInput (hardware-level) reconhecido pelo Roblox."""
    if sys.platform == "win32":
        ax, ay = _pixel_para_absoluto(int(x), int(y))
        _enviar_mouse_win(_MOUSEEVENTF_MOVE | _MOUSEEVENTF_ABSOLUTE, ax, ay)
        time.sleep(0.03)
        _enviar_mouse_win(_MOUSEEVENTF_LEFTDOWN)
        time.sleep(segurar_seg)
        _enviar_mouse_win(_MOUSEEVENTF_LEFTUP)
    elif pyautogui is not None:
        pyautogui.mouseDown(x=x, y=y, button="left")
        time.sleep(segurar_seg)
        pyautogui.mouseUp(x=x, y=y, button="left")


def _arrastar_sendinput(x1: int, y1: int, x2: int, y2: int) -> None:
    """Arrasta e solta a peça (fallback caso o clique-e-clique não mova)."""
    _mover_mouse_suave(x1, y1, duracao=0.16)
    time.sleep(0.05)
    if sys.platform == "win32":
        _enviar_mouse_win(_MOUSEEVENTF_LEFTDOWN)
        time.sleep(0.10)
        _mover_mouse_suave(x2, y2, duracao=0.25)
        time.sleep(0.08)
        _enviar_mouse_win(_MOUSEEVENTF_LEFTUP)
    elif pyautogui is not None:
        pyautogui.mouseDown(x=x1, y=y1, button="left")
        time.sleep(0.10)
        pyautogui.moveTo(x2, y2, duration=0.25)
        time.sleep(0.08)
        pyautogui.mouseUp(x=x2, y=y2, button="left")


def capturar_tela_bgr() -> np.ndarray:
    """Captura o monitor principal em formato BGR (OpenCV) sem warnings."""
    if mss is None:
        raise RuntimeError("Biblioteca 'mss' não instalada. Rode: pip install mss")
    classe_mss = getattr(mss, "MSS", None) or mss.mss
    with classe_mss() as sct:
        monitor = sct.monitors[1]
        img = np.array(sct.grab(monitor))
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)


def detectar_tabuleiro(img_bgr: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """Localiza automaticamente o quadrado (x, y, w, h) do tabuleiro 8x8 do CHECKMATE!."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

    mascara_bege_marrom = cv2.inRange(hsv, np.array([10, 35, 110]), np.array([38, 175, 255]))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (19, 19))
    fechada = cv2.morphologyEx(mascara_bege_marrom, cv2.MORPH_CLOSE, kernel)

    contornos, _ = cv2.findContours(fechada, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contornos:
        return None

    h_img, w_img = img_bgr.shape[:2]
    area_min = (h_img * w_img) * 0.08

    melhor_caixa = None
    melhor_area = 0

    for cnt in contornos:
        x, y, w, h = cv2.boundingRect(cnt)
        area = w * h
        if area < area_min:
            continue
        razao = w / float(max(1, h))
        if not (0.90 <= razao <= 1.12):
            continue
        if area > melhor_area:
            melhor_area = area
            melhor_caixa = (x, y, w, h)

    if melhor_caixa is None:
        return None

    x, y, w, h = melhor_caixa
    if h > w:
        y += h - w
        h = w
    elif w > h:
        w = h

    if not _validar_padrao_xadrez(img_bgr[y : y + h, x : x + w]):
        return None

    return (x, y, w, h)


def _validar_padrao_xadrez(recorte_bgr: np.ndarray) -> bool:
    """Confirma que o recorte realmente é um tabuleiro 8x8 alternando claro/escuro."""
    h, w = recorte_bgr.shape[:2]
    if h < 160 or w < 160:
        return False
    cinza = cv2.cvtColor(recorte_bgr, cv2.COLOR_BGR2GRAY)
    ch, cw = h / 8.0, w / 8.0

    claras, escuras = [], []
    for r in range(2, 6):
        for c in range(8):
            y1, y2 = int(r * ch + ch * 0.12), int(r * ch + ch * 0.30)
            x1, x2 = int(c * cw + cw * 0.70), int(c * cw + cw * 0.88)
            val = float(np.median(cinza[y1:y2, x1:x2]))
            if (r + c) % 2 == 0:
                claras.append(val)
            else:
                escuras.append(val)

    if not claras or not escuras:
        return False
    return (np.median(claras) - np.median(escuras)) >= 18.0


def classificar_casa(celula_bgr: np.ndarray) -> str:
    """Classifica uma casa como 'W' (peça branca), 'B' (peça preta) ou '.' (vazia)."""
    h, w = celula_bgr.shape[:2]
    miolo = celula_bgr[int(h * 0.22) : int(h * 0.82), int(w * 0.22) : int(w * 0.78)]
    if miolo.size == 0:
        return "."

    hsv = cv2.cvtColor(miolo, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]

    frac_branca = float(np.mean((v > 235) & (s < 35)))
    frac_preta = float(np.mean(v < 45))

    if frac_branca >= 0.08:
        return "W"
    if frac_preta >= 0.12:
        return "B"
    return "."


def ler_grade_ocupacao(
    img_bgr: np.ndarray,
    caixa: Tuple[int, int, int, int],
) -> List[List[str]]:
    """Retorna matriz 8x8 de ocupação ('W', 'B', '.') na orientação da tela (linha 0 = topo)."""
    x, y, w, h = caixa
    ch, cw = h / 8.0, w / 8.0
    grade: List[List[str]] = []
    for r in range(8):
        linha: List[str] = []
        for c in range(8):
            y1, y2 = int(y + r * ch), int(y + (r + 1) * ch)
            x1, x2 = int(x + c * cw), int(x + (c + 1) * cw)
            linha.append(classificar_casa(img_bgr[y1:y2, x1:x2]))
        grade.append(linha)
    return grade


def detectar_cor_ia(grade: List[List[str]]) -> bool:
    """Detecta se a IA está jogando de Brancas (True) ou Pretas (False) pelas fileiras de baixo."""
    brancas_baixo = sum(cell == "W" for r in (6, 7) for cell in grade[r])
    pretas_baixo = sum(cell == "B" for r in (6, 7) for cell in grade[r])
    return brancas_baixo >= pretas_baixo


def grade_esperada_do_board(board: chess.Board, ia_eh_branca: bool) -> List[List[str]]:
    """Converte o estado interno do python-chess para a mesma matriz 8x8 da tela."""
    grade = [["." for _ in range(8)] for _ in range(8)]
    for sq, piece in board.piece_map().items():
        rank = chess.square_rank(sq)
        file_ = chess.square_file(sq)
        if ia_eh_branca:
            r, c = 7 - rank, file_
        else:
            r, c = rank, 7 - file_
        grade[r][c] = "W" if piece.color == chess.WHITE else "B"
    return grade


def diferenca_grades(g1: List[List[str]], g2: List[List[str]]) -> int:
    """Conta quantas casas diferem entre duas matrizes 8x8."""
    return sum(g1[r][c] != g2[r][c] for r in range(8) for c in range(8))


def detectar_lance_adversario(
    board: chess.Board,
    grade_atual: List[List[str]],
    ia_eh_branca: bool,
) -> Optional[chess.Move]:
    """Encontra o lance legal do adversário que gera exatamente a grade vista na tela."""
    melhor_lance = None
    menor_diff = 999

    for mv in board.legal_moves:
        if mv.promotion is not None and mv.promotion != chess.QUEEN:
            continue
        board.push(mv)
        esperada = grade_esperada_do_board(board, ia_eh_branca)
        diff = diferenca_grades(grade_atual, esperada)
        board.pop()

        if diff == 0:
            return mv
        if diff < menor_diff:
            menor_diff = diff
            melhor_lance = mv

    if menor_diff <= 1:
        return melhor_lance
    return None


def casa_para_pixel(
    square: int,
    caixa: Tuple[int, int, int, int],
    ia_eh_branca: bool,
) -> Tuple[int, int]:
    """Converte uma casa do python-chess no ponto central (px, py) da tela."""
    x, y, w, h = caixa
    rank = chess.square_rank(square)
    file_ = chess.square_file(square)
    if ia_eh_branca:
        r, c = 7 - rank, file_
    else:
        r, c = rank, 7 - file_
    px = int(x + (c + 0.5) * (w / 8.0))
    py = int(y + (r + 0.5) * (h / 8.0))
    return px, py


def executar_clique_lance(
    move: chess.Move,
    caixa: Tuple[int, int, int, int],
    ia_eh_branca: bool,
    board_antes: chess.Board,
) -> bool:
    """Executa o lance (clique-e-clique + fallback arrastar-e-soltar) e confirma se moveu."""
    x1, y1 = casa_para_pixel(move.from_square, caixa, ia_eh_branca)
    x2, y2 = casa_para_pixel(move.to_square, caixa, ia_eh_branca)
    grade_antes = grade_esperada_do_board(board_antes, ia_eh_branca)

    # Tentativa 1: Clique-e-clique suave via SendInput
    _mover_mouse_suave(x1, y1, duracao=0.20)
    time.sleep(0.06)
    _clique_sendinput(x1, y1, segurar_seg=0.11)
    time.sleep(0.22)

    _mover_mouse_suave(x2, y2, duracao=0.22)
    time.sleep(0.06)
    _clique_sendinput(x2, y2, segurar_seg=0.11)
    if move.promotion is not None:
        time.sleep(0.25)
        _clique_sendinput(x2, y2, segurar_seg=0.11)

    time.sleep(0.28)
    grade_depois = ler_grade_ocupacao(capturar_tela_bgr(), caixa)
    if diferenca_grades(grade_antes, grade_depois) > 0:
        return True

    # Tentativa 2 (fallback automático): Arrastar e soltar a peça
    print("  [Aviso] Clique simples não moveu; tentando arrastar-e-soltar...")
    _arrastar_sendinput(x1, y1, x2, y2)
    if move.promotion is not None:
        time.sleep(0.25)
        _clique_sendinput(x2, y2, segurar_seg=0.11)

    time.sleep(0.28)
    grade_depois2 = ler_grade_ocupacao(capturar_tela_bgr(), caixa)
    return diferenca_grades(grade_antes, grade_depois2) > 0


def motivo_fim_de_jogo(board: chess.Board) -> Optional[str]:
    """Retorna o motivo do encerramento instantâneo se a partida acabou."""
    if board.is_checkmate():
        vencedor = "BRANCAS" if board.turn == chess.BLACK else "PRETAS"
        return f"XEQUE-MATE! Vitória das {vencedor}."
    if board.is_stalemate():
        return "AFOGAMENTO (Empate)!"
    if board.is_insufficient_material():
        return "EMPATE por material insuficiente!"
    if board.is_seventyfive_moves() or board.is_fivefold_repetition():
        return "EMPATE automático pelas regras!"
    return None


def rodar_partida_roblox(modelo, conhecimento: Dict) -> None:
    """Detecta a tela do CHECKMATE! e joga a partida completa até o fim ou F7."""
    print("\n[F6] Verificando tela do Roblox...")
    img = capturar_tela_bgr()
    caixa = detectar_tabuleiro(img)

    if caixa is None:
        print("[Aviso] Nenhum tabuleiro do CHECKMATE! detectado na tela.")
        return

    grade_inicial = ler_grade_ocupacao(img, caixa)
    ia_eh_branca = detectar_cor_ia(grade_inicial)
    cor_ia = chess.WHITE if ia_eh_branca else chess.BLACK
    nome_cor = "BRANCAS" if ia_eh_branca else "PRETAS"

    print(f"[Jogo Detectado] Tabuleiro em {caixa} | IA jogando de {nome_cor}!")
    print("[Controle] Aperte F7 a qualquer momento para parar manualmente.")

    board = chess.Board()

    if not ia_eh_branca and diferenca_grades(grade_inicial, grade_esperada_do_board(board, False)) > 0:
        mv_inicial = detectar_lance_adversario(board, grade_inicial, False)
        if mv_inicial is not None:
            print(f"[Adversário] Já jogou: {mv_inicial.uci()}")
            board.push(mv_inicial)

    frames_sem_tabuleiro = 0
    falhas_clique = 0

    while True:
        if keyboard is not None and keyboard.is_pressed("f7"):
            print("\n[Parada] F7 pressionado. Bot pausado.")
            return

        fim = motivo_fim_de_jogo(board)
        if fim:
            print(f"\n[FIM INSTANTÂNEO] {fim}")
            return

        if board.turn == cor_ia:
            lance, motivo = escolher_melhor_lance(
                modelo,
                board,
                conhecimento,
                profundidade=PROFUNDIDADE_BUSCA,
                usar_livro=True,
            )
            if lance is None:
                print("\n[FIM INSTANTÂNEO] Sem lances legais disponíveis.")
                return

            print(f"[IA - {nome_cor}] Jogando {lance.uci()}  ({motivo})")
            moveu = executar_clique_lance(lance, caixa, ia_eh_branca, board)
            if not moveu:
                falhas_clique += 1
                print(
                    "  [Erro de Clique] O Roblox não registrou o lance. "
                    "Confira se a janela do Roblox está em foco (ou rode o PowerShell como Administrador)."
                )
                if falhas_clique >= 2:
                    print("[Parada] Pausando para evitar dessincronização. Aperte F6 quando estiver pronto.")
                    return
                time.sleep(0.6)
                continue

            falhas_clique = 0
            board.push(lance)

            fim = motivo_fim_de_jogo(board)
            if fim:
                print(f"\n[FIM INSTANTÂNEO] {fim}")
                return

            time.sleep(0.40)
            continue

        time.sleep(INTERVALO_VERIFICACAO_SEG)
        img_atual = capturar_tela_bgr()

        x, y, w, h = caixa
        if not _validar_padrao_xadrez(img_atual[y : y + h, x : x + w]):
            frames_sem_tabuleiro += 1
            if frames_sem_tabuleiro >= 4:
                print("\n[FIM] Tabuleiro saiu da tela (fim de partida ou menu). Bot parado.")
                return
            continue
        frames_sem_tabuleiro = 0

        grade_atual = ler_grade_ocupacao(img_atual, caixa)
        if diferenca_grades(grade_atual, grade_esperada_do_board(board, ia_eh_branca)) == 0:
            continue

        time.sleep(0.15)
        img_confirm = capturar_tela_bgr()
        grade_confirm = ler_grade_ocupacao(img_confirm, caixa)

        lance_adv = detectar_lance_adversario(board, grade_confirm, ia_eh_branca)
        if lance_adv is not None:
            print(f"[Adversário] Jogou: {lance_adv.uci()}")
            board.push(lance_adv)


def main() -> None:
    if keyboard is None or mss is None:
        print(
            "[Erro] Instale as bibliotecas de visão e controle antes de rodar:\n"
            "  pip install mss opencv-python pyautogui keyboard"
        )
        return

    modelo = carregar_ou_criar_cerebro()
    modelo.eval()
    conhecimento = carregar_conhecimento()

    print("=" * 66)
    print("  JOGADOR ROBLOX (CHECKMATE!) — CÉREBRO BETA v2 PRONTO")
    print("=" * 66)
    print(f"  Geração do Cérebro : {conhecimento['geracao']}")
    print(f"  Aberturas Ativas   : {len(conhecimento['aberturas'])}")
    print(f"  Profundidade Busca : {PROFUNDIDADE_BUSCA}")
    print("-" * 66)
    print("  [F6] Detectar tabuleiro na tela e iniciar partida")
    print("  [F7] Parar partida imediatamente")
    print("  [Ctrl+C] Fechar programa")
    print("=" * 66)

    while True:
        try:
            keyboard.wait("f6")
            time.sleep(0.25)
            rodar_partida_roblox(modelo, conhecimento)
            print("\n[Pronto] Aguardando próximo F6 para nova partida...")
            time.sleep(0.5)
        except KeyboardInterrupt:
            print("\nEncerrando jogador do Roblox.")
            break


if __name__ == "__main__":
    main()
