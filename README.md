# Dor - Assistente Multimodal Acessivel (PUC-Campinas)

Assistente acessivel por voz e texto para pessoas com baixa visao no portal da PUC-Campinas, usando Google ADK + Gemini Live API (WebSocket), Rede Neural MLP Residual em PyTorch (models/dor_top1.pt) e Graph-Enhanced RAG em memoria (data/graph_rag_index.pt).

## Resultados
- Navegacao Direta (dor_top1.pt): 70,0% acuracia direta (14/20), 76,6% macro e 0,829 MRR sobre 78 destinos oficiais.
- Graph-Enhanced RAG (NetworkX): 784 nos e 1.794 arestas sobre 29 PDFs oficiais, com citacao de arquivo/pagina e abstencao.
- Resiliencia Free Tier: fallback lexical automatico em navigator.py e rag_graph.py.

## Como Reproduzir
1. git clone [https://github.com/elvenj/Projeto-dor-acessibilidade.git](https://github.com/elvenj/Projeto-dor-acessibilidade.git) && cd Projeto-dor-acessibilidade
2. python3 -m venv .venv && source .venv/bin/activate
3. pip install -r requirements.txt
4. Crie .env com GOOGLE_API_KEY=sua_chave_aqui
5. uvicorn backend.main:app --reload --port 8000
6. Carregue a pasta extension/ em chrome://extensions (Modo desenvolvedor -> Carregar sem compactacao).
