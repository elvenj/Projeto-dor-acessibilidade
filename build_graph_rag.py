import json
import math
import time
from pathlib import Path
from urllib.parse import quote
from urllib.request import Request, urlopen

import fitz  # PyMuPDF
import networkx as nx
import torch
from dotenv import load_dotenv
from google import genai
from torch.nn import functional as F

load_dotenv()

PASTA_PDFS = Path("data/pdfs")
PASTA_PDFS.mkdir(parents=True, exist_ok=True)
INDEX_PATH = Path("data/graph_rag_index.pt")
CACHE_PATH = Path("data/rag_embeddings_cache.pt")

# 1. Baixar exclusivamente os PDFs oficiais da pasta datas do seu repositório
API_TREE = "https://api.github.com/repos/elvenj/Projeto-dor-acessibilidade/git/trees/main?recursive=1"
req = Request(API_TREE, headers={"User-Agent": "Dor-Challenge2-RAG"})
with urlopen(req, timeout=20) as resp:
    tree = json.loads(resp.read().decode("utf-8"))["tree"]

pdfs_remotos = [
    item["path"] for item in tree
    if "/datas/" in f"/{item['path']}" and item["path"].lower().endswith(".pdf")
]
if not pdfs_remotos:
    raise RuntimeError("Nenhum PDF encontrado na árvore do repositório. Verifique se o repositório é público.")

print(f"Encontrados {len(pdfs_remotos)} PDFs oficiais no repositório.")
for remote_path in pdfs_remotos:
    nome_arquivo = Path(remote_path).name
    destino = PASTA_PDFS / nome_arquivo
    if not destino.exists():
        raw_url = f"https://raw.githubusercontent.com/elvenj/Projeto-dor-acessibilidade/main/{quote(remote_path)}"
        with urlopen(Request(raw_url, headers={"User-Agent": "Dor-Challenge2-RAG"}), timeout=30) as r:
            destino.write_bytes(r.read())
        print(f"  Baixado: {nome_arquivo}")

# 2. Extrair chunks por página/seção preservando metadados para citação
chunks = []
for pdf_path in sorted(PASTA_PDFS.glob("*.pdf")):
    doc = fitz.open(pdf_path)
    for num_pag, page in enumerate(doc, start=1):
        texto = " ".join(page.get_text("text").split())
        if len(texto) < 120:
            continue
        # Divide páginas longas em blocos de ~900 caracteres com sobreposição
        passo = 800
        for inicio in range(0, len(texto), passo):
            trecho = texto[inicio:inicio + 950].strip()
            if len(trecho) >= 120:
                chunks.append({
                    "id": len(chunks),
                    "arquivo": pdf_path.name,
                    "pagina": num_pag,
                    "texto": trecho,
                })

print(f"Total de trechos documentais extraídos: {len(chunks)}")

# 3. Gerar Embeddings com controle de taxa do Free Tier (100 req/min)
client = genai.Client()
cache = torch.load(CACHE_PATH, weights_only=True) if CACHE_PATH.exists() else {}

faltantes = [c["texto"] for c in chunks if c["texto"] not in cache]
if faltantes:
    print(f"Gerando embeddings para {len(faltantes)} trechos novos...")
    for i in range(0, len(faltantes), 45):
        if i > 0:
            print("  Pausa de 62s para respeitar cota do Free Tier...")
            time.sleep(62)
        lote = faltantes[i:i + 45]
        res = client.models.embed_content(model="gemini-embedding-001", contents=lote)
        for txt, emb in zip(lote, res.embeddings):
            cache[txt] = torch.tensor(emb.values, dtype=torch.float32)
        torch.save(cache, CACHE_PATH)

emb_matrix = F.normalize(torch.stack([cache[c["texto"]] for c in chunks]), dim=-1)

# 4. Construir Grafo de Conhecimento em Memória (NetworkX)
G = nx.Graph()
for c in chunks:
    G.add_node(c["id"], arquivo=c["arquivo"], pagina=c["pagina"])

# Arestas sequenciais (continuidade dentro do mesmo PDF)
for i in range(len(chunks) - 1):
    if chunks[i]["arquivo"] == chunks[i + 1]["arquivo"]:
        G.add_edge(i, i + 1, tipo="SEQUENCIA", peso=0.95)

# Arestas semânticas cruzadas entre trechos/documentos distintos (cosseno >= 0.80)
sim_matrix = emb_matrix @ emb_matrix.T
n = len(chunks)
for i in range(n):
    top_vizinhos = torch.topk(sim_matrix[i], k=min(4, n))
    for score, j in zip(top_vizinhos.values.tolist(), top_vizinhos.indices.tolist()):
        if i != j and score >= 0.80:
            G.add_edge(i, j, tipo="SEMANTICO", peso=round(score, 4))

print(f"Grafo construído: {G.number_of_nodes()} nós | {G.number_of_edges()} arestas")

# Salvar índice completo para uso imediato na Tool do Agente ADK
edges_serializadas = [
    {"u": u, "v": v, "tipo": d["tipo"], "peso": d["peso"]}
    for u, v, d in G.edges(data=True)
]
torch.save({
    "chunks": chunks,
    "embeddings": emb_matrix,
    "edges": edges_serializadas,
}, INDEX_PATH)

# 5. Benchmark Comparativo: Similaridade Pura vs. Graph-Enhanced RAG
def buscar_similaridade_pura(q_emb: torch.Tensor, k: int = 3):
    scores = (emb_matrix @ q_emb).squeeze()
    top = torch.topk(scores, k=k)
    return [(chunks[i], float(s)) for s, i in zip(top.values.tolist(), top.indices.tolist())]

def buscar_com_grafo(q_emb: torch.Tensor, top_sementes: int = 2, max_total: int = 4):
    scores = (emb_matrix @ q_emb).squeeze()
    sementes = torch.topk(scores, k=top_sementes).indices.tolist()
    selecionados = {}
    for s_idx in sementes:
        selecionados[s_idx] = (float(scores[s_idx]), "SEMENTE_VETORIAL")
        for vizinho in G.neighbors(s_idx):
            if vizinho not in selecionados:
                tipo_aresta = G[s_idx][vizinho]["tipo"]
                selecionados[vizinho] = (float(scores[vizinho]), f"EXPANSAO_GRAFO({tipo_aresta})")
    ordenados = sorted(selecionados.items(), key=lambda x: x[1][0], reverse=True)[:max_total]
    return [(chunks[idx], info[0], info[1]) for idx, info in ordenados]

consultas_teste = [
    "Quais documentos preciso entregar para matrícula ou vestibular?",
    "Como validar atividades complementares no portal?",
    "Como funciona o programa de permanência acadêmica e bolsas?",
]

print("\n=== Comparativo: Similaridade Vetorial vs. Graph-Enhanced RAG ===")
for q in consultas_teste:
    q_res = client.models.embed_content(model="gemini-embedding-001", contents=[q])
    q_vec = F.normalize(torch.tensor(q_res.embeddings[0].values, dtype=torch.float32), dim=-1)

    res_vec = buscar_similaridade_pura(q_vec, k=3)
    res_graph = buscar_com_grafo(q_vec, top_sementes=2, max_total=4)

    fontes_vec = {f"{c['arquivo']} (p.{c['pagina']})" for c, _ in res_vec}
    fontes_graph = {f"{c['arquivo']} (p.{c['pagina']}) [{origem}]" for c, _, origem in res_graph}

    print(f"\nPergunta: {q}")
    print(f"  [Vetor Puro]  -> {len(fontes_vec)} fontes: {', '.join(sorted(fontes_vec))}")
    print(f"  [Grafo + Vet] -> {len(fontes_graph)} fontes: {', '.join(sorted(fontes_graph))}")

print(f"\nÍndice salvo em {INDEX_PATH}")
