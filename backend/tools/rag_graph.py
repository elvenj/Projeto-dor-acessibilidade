import re
import unicodedata
from pathlib import Path
from typing import Any, Dict

import networkx as nx
import torch
from dotenv import load_dotenv
from google import genai
from torch.nn import functional as F

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent.parent
INDEX_DATA = torch.load(BASE_DIR / "data" / "graph_rag_index.pt", map_location="cpu", weights_only=True)

CHUNKS = INDEX_DATA["chunks"]
EMB_MATRIX = INDEX_DATA["embeddings"]

GRAFO = nx.Graph()
for c in CHUNKS:
    GRAFO.add_node(c["id"], arquivo=c["arquivo"], pagina=c["pagina"])
for e in INDEX_DATA["edges"]:
    GRAFO.add_edge(e["u"], e["v"], tipo=e["tipo"], peso=e["peso"])

_genai_client = None

def _get_client() -> genai.Client:
    global _genai_client
    if _genai_client is None:
        _genai_client = genai.Client()
    return _genai_client

def _normalizar_tokens(texto: str) -> set[str]:
    forma = unicodedata.normalize("NFKD", texto.casefold())
    forma = "".join(c for c in forma if not unicodedata.combining(c))
    return {t for t in re.findall(r"[a-z0-9]+", forma) if len(t) >= 3}

def _scores_consulta(pergunta: str) -> tuple[torch.Tensor, str]:
    try:
        res = _get_client().models.embed_content(model="gemini-embedding-001", contents=[pergunta])
        q_vec = F.normalize(torch.tensor(res.embeddings[0].values, dtype=torch.float32), dim=-1)
        return (EMB_MATRIX @ q_vec).squeeze(), "vetorial_grafo"
    except Exception:
        # Fallback lexical se a cota diária do Free Tier de embeddings estiver esgotada
        q_tokens = _normalizar_tokens(pergunta)
        scores = []
        for c in CHUNKS:
            c_tokens = _normalizar_tokens(c["texto"])
            inter = len(q_tokens & c_tokens)
            scores.append(inter / max(1, len(q_tokens)))
        return torch.tensor(scores, dtype=torch.float32), "lexical_grafo"

def consultar_regras_institucionais(pergunta: str) -> Dict[str, Any]:
    """Consulta os manuais, editais e guias oficiais da PUC-Campinas usando Graph-Enhanced RAG.

    Args:
        pergunta: Dúvida sobre regras, documentos de matrícula, bolsas, permanência ou procedimentos acadêmicos.

    Returns:
        Trechos oficiais recuperados via expansão em grafo com citação de arquivo e página.
    """
    scores, modo = _scores_consulta(pergunta)
    melhor_score = float(scores.max().item())

    # Abstenção estrita quando não há evidência suficiente na base documental
    limiar = 0.55 if modo == "vetorial_grafo" else 0.15
    if melhor_score < limiar:
        return {
            "status": "evidencia_insuficiente",
            "mensagem": "Não encontrei essa regra nos documentos oficiais da PUC-Campinas indexados.",
            "evidencias": [],
        }

    sementes = torch.topk(scores, k=2).indices.tolist()
    selecionados = {}
    for s_idx in sementes:
        selecionados[s_idx] = (float(scores[s_idx]), "SEMENTE")
        for vizinho in GRAFO.neighbors(s_idx):
            if vizinho not in selecionados:
                tipo_aresta = GRAFO[s_idx][vizinho]["tipo"]
                selecionados[vizinho] = (float(scores[vizinho]), f"GRAFO_{tipo_aresta}")

    ordenados = sorted(selecionados.items(), key=lambda x: x[1][0], reverse=True)[:4]
    evidencias = [
        {
            "fonte": f"{CHUNKS[idx]['arquivo']} (pág. {CHUNKS[idx]['pagina']})",
            "origem_grafo": info[1],
            "trecho": CHUNKS[idx]["texto"],
        }
        for idx, info in ordenados
    ]

    return {
        "status": "evidencias_encontradas",
        "modo_recuperacao": modo,
        "evidencias": evidencias,
    }
