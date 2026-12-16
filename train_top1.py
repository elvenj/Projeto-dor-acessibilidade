import csv
import hashlib
import html
import io
import json
import math
import os
import random
import re
import time
import unicodedata
from collections import defaultdict
from pathlib import Path
from urllib.parse import unquote, urlsplit, urlunsplit
from urllib.request import Request, urlopen

import torch
from dotenv import load_dotenv
from google import genai
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

load_dotenv()

SEMENTE = 42
torch.manual_seed(SEMENTE)
DISPOSITIVO = torch.device("cpu")

COMMIT = "77f859781ae9b52760b19cf9416b4fc24c48f9b5"
REPO = "GuiGuedes10/Dor-Residencia-Eldorado"
PASTA_REPO = "prototipos/classificador-elementos"
RAIZ_DADOS = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{PASTA_REPO}"

PASTA_DADOS = Path("data")
PASTA_MODELOS = Path("models")
PASTA_DADOS.mkdir(exist_ok=True)
PASTA_MODELOS.mkdir(exist_ok=True)

ARQUIVOS = {
    "coleta.csv": "ee567d3cf2b74261b129e0aa3b9aeffc8a201bc44c0d441b5c2cfc006dd2e883",
    "dataset_pesquisa.json": "0a0f12494132076405a002e878c72a78a6a05e9aa9aecd6955ee0102b95f5e7a",
    "elementos_cursos.json": "25518fd0bace2792e66359baf28eb7bc48ef964b17c8edc5186058776ccaa9b9",
    "elementos_portal.json": "f6c8cdc737014d8816f6cd514dfd689e3abe3b4b45319eaa10202b05c2a7c2c5",
}

ALVOS_CURADOS = {
    "cartao de confirmacao": "https://portal-ingresso.puc-campinas.edu.br/processo-seletivo/r/historico",
    "central de atendimento": "https://www.puc-campinas.edu.br/caa/",
    "ciencia-de-dados": "https://vestibular.puc-campinas.edu.br/curso/ciencia-de-dados-e-inteligencia-artificial/",
    "credito estudantil": "https://creditoestudantil.puc-campinas.edu.br/",
    "curso/artes-visuais": "https://vestibular.puc-campinas.edu.br/curso/artes-visuais-licenciatura/",
    "curso/ciencias-biologicas": "https://vestibular.puc-campinas.edu.br/curso/ciencias-biologicas-bacharelado/",
    "curso/engenharia-ambiental": "https://vestibular.puc-campinas.edu.br/curso/engenharia-ambiental-e-sanitaria/",
    "curso/letras": "https://vestibular.puc-campinas.edu.br/curso/letras-portugues-ingles-bacharelado/",
    "fies": "https://www.puc-campinas.edu.br/financiamento-bolsas/",
    "inscricoes encerradas": "https://puccampinasinscricao.crmeducacional.com/login/1016",
    "libras": "https://vimeo.com/showcase/12385715",
    "programa de acessibilidade": "https://www.puc-campinas.edu.br/prograd/proaces/",
    "vestibular social": "https://wl.sis.puc-campinas.edu.br/websist/portal/vestibularsocial/resultados.aspx",
}

def obter_dado(nome: str) -> str:
    caminho = PASTA_DADOS / nome
    if caminho.exists():
        conteudo = caminho.read_bytes()
    else:
        req = Request(f"{RAIZ_DADOS}/{nome}", headers={"User-Agent": "Dor-Challenge2/1.0"})
        with urlopen(req, timeout=15) as resp:
            conteudo = resp.read()
        caminho.write_bytes(conteudo)
    if hashlib.sha256(conteudo).hexdigest() != ARQUIVOS[nome]:
        raise ValueError(f"SHA-256 inválido para {nome}")
    return conteudo.decode("utf-8-sig")

def limpar(texto: str) -> str:
    return " ".join(html.unescape(texto or "").split())

def palavras(texto: str):
    forma = unicodedata.normalize("NFKD", texto.casefold())
    forma = "".join(c for c in forma if not unicodedata.combining(c))
    return re.findall(r"[a-z0-9]+", forma)

def url_chave(url: str) -> str:
    partes = urlsplit(url)
    caminho = partes.path.rstrip("/") or "/"
    return urlunsplit((partes.scheme, partes.netloc.lower(), caminho, partes.query, partes.fragment))

# 1. Carregar catálogo oficial (78 URLs únicas)
elementos_por_url = {}
for nome in ("elementos_cursos.json", "elementos_portal.json"):
    doc = json.loads(obter_dado(nome))
    for item in doc["links"]:
        texto = limpar(item["text"])
        url = item["url"]
        contexto = limpar(item.get("contexto"))
        caminho_url = unquote(urlsplit(url).path).replace("/", " ").replace("-", " ")
        descricao = limpar(f"{texto} | {contexto} | {caminho_url}")
        elementos_por_url.setdefault(url_chave(url), {
            "texto": texto,
            "url": url,
            "contexto": contexto,
            "descricao": descricao,
            "origem": nome,
        })

elementos = list(elementos_por_url.values())
indice_por_url = {k: i for i, k in enumerate(elementos_por_url)}
(PASTA_DADOS / "catalogo_oficial.json").write_text(json.dumps(elementos, ensure_ascii=False, indent=2), encoding="utf-8")

def resolver_alvo(alvo: str) -> int:
    if alvo in ALVOS_CURADOS:
        return indice_por_url[url_chave(ALVOS_CURADOS[alvo])]
    matches = []
    for i, el in enumerate(elementos):
        caminho = unquote(urlsplit(el["url"]).path).strip("/")
        if caminho == alvo or ("/" not in alvo and caminho.rsplit("/", 1)[-1] == alvo):
            matches.append(i)
    if len(matches) != 1:
        raise ValueError(f"Alvo ambíguo: {alvo}")
    return matches[0]

# 2. Carregar pares consulta -> alvo
casos = []
vistos = {}
for arq, linhas in (
    ("coleta.csv", list(csv.DictReader(io.StringIO(obter_dado("coleta.csv"))))),
    ("dataset_pesquisa.json", json.loads(obter_dado("dataset_pesquisa.json"))["casos"]),
):
    for linha in linhas:
        if not linha.get("presente_no_corpus", True):
            continue
        consulta = limpar(linha["intencao"])
        chave = " ".join(palavras(consulta))
        idx = resolver_alvo(linha["alvo"].strip())
        if chave not in vistos:
            vistos[chave] = idx
            casos.append({"consulta": consulta, "alvo_idx": idx})

grupos = defaultdict(list)
for c in casos:
    grupos[c["alvo_idx"]].append(c)

# Partição idêntica por URL-alvo (semente 42)
rng = random.Random(SEMENTE)
ids = sorted(grupos)
q_res = max(1, round(len(ids) * 0.20))
total = sum(map(len, grupos.values()))
melhores_partes, menor_desvio = None, math.inf
for _ in range(1500):
    rng.shuffle(ids)
    partes = (ids[2 * q_res:], ids[:q_res], ids[q_res:2 * q_res])
    if any(len({elementos[i]["origem"] for i in p}) < 2 for p in partes):
        continue
    desvio = sum(abs(sum(len(grupos[i]) for i in p) / total - f) for p, f in zip(partes, (0.60, 0.20, 0.20)))
    if desvio < menor_desvio:
        menor_desvio, melhores_partes = desvio, tuple(set(p) for p in partes)

ids_treino, ids_val, ids_teste = melhores_partes
treino = [c for c in casos if c["alvo_idx"] in ids_treino]
val = [c for c in casos if c["alvo_idx"] in ids_val]
teste = [c for c in casos if c["alvo_idx"] in ids_teste]

# 3. Gerar Embeddings Semânticos com cache local
client = genai.Client()
cache_path = PASTA_DADOS / "embeddings_cache.pt"
cache = torch.load(cache_path, weights_only=True) if cache_path.exists() else {}

def embed_textos(textos):
    faltantes = [t for t in dict.fromkeys(textos) if t not in cache]
    if faltantes:
        print(f"Gerando {len(faltantes)} embeddings via gemini-embedding-001...")
        for i in range(0, len(faltantes), 40):
            if i > 0:
                print("Aguardando 62s para respeitar o limite de 100 req/min do Free Tier...")
                time.sleep(62)
            lote = faltantes[i:i + 40]
            res = client.models.embed_content(model="gemini-embedding-001", contents=lote)
            for txt, emb in zip(lote, res.embeddings):
                cache[txt] = torch.tensor(emb.values, dtype=torch.float32)
            torch.save(cache, cache_path)
    return torch.stack([cache[t] for t in textos])

emb_candidatos = embed_textos([e["descricao"] for e in elementos])
textos_treino = [c["consulta"] for c in treino] + [elementos[i]["texto"] for i in ids_treino]
alvos_treino = torch.tensor([c["alvo_idx"] for c in treino] + list(ids_treino), dtype=torch.long)

emb_treino = embed_textos(textos_treino)
emb_val = embed_textos([c["consulta"] for c in val])
alvos_val = torch.tensor([c["alvo_idx"] for c in val], dtype=torch.long)
emb_teste = embed_textos([c["consulta"] for c in teste])
alvos_teste = torch.tensor([c["alvo_idx"] for c in teste], dtype=torch.long)

# 4. Rede Neural MLP Residual de Classificação de Destino Direto
class RedeNeuralDestinoDireto(nn.Module):
    def __init__(self, dim_entrada: int, dim_oculta: int = 256, dropout: float = 0.2):
        super().__init__()
        self.projecao = nn.Sequential(
            nn.Linear(dim_entrada, dim_oculta),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_oculta, dim_entrada),
        )
        self.log_escala = nn.Parameter(torch.tensor(math.log(15.0)))

    def codificar(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x + 0.35 * self.projecao(x), dim=-1)

    def forward(self, q: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        zq = self.codificar(F.normalize(q, dim=-1))
        zc = self.codificar(F.normalize(c, dim=-1))
        escala = self.log_escala.exp().clamp(max=40.0)
        return escala * (zq @ zc.T)

dim = emb_candidatos.shape[1]
modelo = RedeNeuralDestinoDireto(dim_entrada=dim).to(DISPOSITIVO)
otimizador = torch.optim.AdamW(modelo.parameters(), lr=1e-3, weight_decay=0.02)
criterio = nn.CrossEntropyLoss()

loader = DataLoader(TensorDataset(emb_treino, alvos_treino), batch_size=16, shuffle=True)
melhor_val_loss = math.inf
melhores_pesos = None

for epoca in range(1, 51):
    modelo.train()
    for bx, by in loader:
        otimizador.zero_grad()
        logits = modelo(bx, emb_candidatos)
        loss = criterio(logits, by)
        loss.backward()
        otimizador.step()

    modelo.eval()
    with torch.inference_mode():
        val_logits = modelo(emb_val, emb_candidatos)
        val_loss = criterio(val_logits, alvos_val).item()
        if val_loss < melhor_val_loss:
            melhor_val_loss = val_loss
            melhores_pesos = {k: v.detach().clone() for k, v in modelo.state_dict().items()}

modelo.load_state_dict(melhores_pesos)
modelo.eval()

with torch.inference_mode():
    scores_teste = modelo(emb_teste, emb_candidatos)
    ordem = scores_teste.argsort(dim=1, descending=True)
    pos = ordem.eq(alvos_teste[:, None]).to(torch.int64).argmax(dim=1) + 1

    acertos_diretos = (pos == 1)
    acuracia = acertos_diretos.float().mean().item()
    mrr = (1.0 / pos.float()).mean().item()

    # Acurácia Balanceada por Destino (Macro)
    acertos_por_url = defaultdict(list)
    for caso, acertou in zip(teste, acertos_diretos.tolist()):
        acertos_por_url[caso["alvo_idx"]].append(float(acertou))
    acuracia_macro = sum(sum(v) / len(v) for v in acertos_por_url.values()) / len(acertos_por_url)

print("\n=== Avaliação Final — Destino Único Direto (20 consultas reservadas / 78 destinos) ===")
print(f"Acurácia (Acerto Direto):            {int(acertos_diretos.sum())}/20 ({acuracia:.1%})")
print(f"Acurácia Balanceada por Destino:     {acuracia_macro:.1%}")
print(f"MRR (Diagnóstico de Ordenação):      {mrr:.3f}")
print("\nNota metodológica: no relatório anterior (semanas 3 e 4), o baseline TF-IDF obteve 50.0% de acerto direto (Success@1) e 0.644 de MRR.")

torch.save({
    "dim_entrada": dim,
    "pesos": modelo.state_dict(),
    "emb_candidatos": emb_candidatos,
}, PASTA_MODELOS / "dor_top1.pt")
print("Checkpoint salvo em models/dor_top1.pt")
