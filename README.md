# Xadrez IA Beta v1 (Cérebro em Branco + Treinador Ollama)

Primeira versão funcional para treinar uma IA de xadrez no seu PC partindo do **zero absoluto**: sem estilo do Tal, sem aberturas pré-carregadas e sem regras de xadrez embutidas na rede neural.

## Instalação (Windows / Python 3.11)

1. Extraia o `.zip` em uma pasta.
2. Instale as dependências (se já tem PyTorch com CUDA instalado, basta instalar o restante):
   ```bash
   pip install -r requirements.txt
   ```
3. Deixe o **Ollama** rodando no Windows com o modelo `llama3.2` (ou mude `OLLAMA_MODEL` em `config.py`).
4. Execute:
   ```bash
   python main.py
   ```

## Primeiros prompts para testar no Chat

1. **Testar o cérebro em branco antes de ensinar nada:**
   > `Faz um teste agora para ver como o cérebro em branco joga`
2. **Ensinar as regras básicas do xadrez:**
   > `Ensina as regras básicas de movimento para ele parar de tentar lances ilegais e manda treinar 2 horas simuladas`
3. **Pesquisar na internet e ensinar uma abertura:**
   > `Pesquisa na internet sobre a Defesa Siciliana, ensina os primeiros lances e o significado dela para a IA e treina 1 hora`
4. **Moldar o estilo que você quiser (ex.: Mikhail Tal):**
   > `Pesquisa o estilo agressivo do Mikhail Tal, aplica regras de ataque ao rei e sacrifício no cérebro e treina 3 horas`

## Estrutura dos arquivos

- `main.py`: Chat interativo com o Ollama e comandos rápidos (`/status`, `/testar`, `/treinar 2`, `/reset`).
- `agente_ollama.py`: Conecta ao Ollama, interpreta seus prompts, executa pesquisas/treinos e gera o relatório após cada teste.
- `cerebro.py`: Rede neural PyTorch (`CerebroEmBranco`) com saída bruta de 4096 pares de casas (zero conhecimento prévio).
- `treinador.py`: Simulador headless acelerado em `python-chess` + PyTorch (converte horas simuladas em minutos reais) e bateria de avaliação.
- `pesquisa_web.py`: Busca na internet via DuckDuckGo + API pública Lichess Masters Explorer.
- `memoria.py`: Salva regras, aberturas e histórico de testes em `memoria/conhecimento.json`.
