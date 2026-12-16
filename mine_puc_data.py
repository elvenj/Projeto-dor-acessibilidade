import json
import math
import re
import unicodedata
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from urllib.parse import unquote, urlsplit
from urllib.request import Request, urlopen

import fitz  # PyMuPDF
from train_top1 import ids_teste, ids_val

CATALOGO_PATH = Path("data/catalogo_oficial.json")
PDFS_DIR = Path("data/pdfs")
OUT_PATH = Path("data/treino_minerado.json")

catalogo = json.loads(CATALOGO_PATH.read_text(encoding="utf-8"))
urls_bloqueadas = set(ids_teste) | set(ids_val)

STOPWORDS = {
    "a", "o", "as", "os", "de", "da", "do", "das", "dos", "em", "no", "na",
    "nos", "nas", "para", "por", "com", "sem", "sob", "sobre", "e", "ou",
    "que", "se", "um", "uma", "uns", "umas", "ao", "aos", "a", "as", "pelo",
    "pela", "puc", "campinas", "edu", "br", "https", "http", "www"
}

def normalizar_tokens(texto: str) -> list[str]:
    forma = unicodedata.normalize("NFKD", (texto or "").casefold())
    forma = "".join(c for c in forma if not unicodedata.combining(c))
    tokens = [t for t in re.findall(r"[a-z0-9]+", forma) if len(t) >= 3 and t not in STOPWORDS]
    bigramas = [f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens) - 1)]
    return tokens + bigramas

# Construir índice TF-IDF dos 78 destinos oficiais
docs_tokens = [normalizar_tokens(el["descricao"]) for el in catalogo]
N = len(docs_tokens)
df = Counter(tok for toks in docs_tokens for tok in set(toks))
idf = {tok: math.log((N + 1) / (freq + 1)) + 1.0 for tok, freq in df.items()}

def vetorizar(tokens: list[str]) -> dict[str, float]:
    tf = Counter(tokens)
    vec = {t: (c / max(1, len(tokens))) * idf.get(t, 1.0) for t, c in tf.items() if t in idf}
    norma = math.sqrt(sum(v * v for v in vec.values())) or 1.0
    return {t: v / norma for t, v in vec.items()}

vecs_catalogo = [vetorizar(toks) for toks in docs_tokens]

def casar_destino(texto: str) -> tuple[int, float]:
    q_vec = vetorizar(normalizar_tokens(texto))
    if not q_vec:
        return -1, 0.0
    melhor_idx, melhor_score = -1, 0.0
    for idx, c_vec in enumerate(vecs_catalogo):
        score = sum(val * c_vec.get(tok, 0.0) for tok, val in q_vec.items())
        if score > melhor_score:
            melhor_score = score
            melhor_idx = idx
    return melhor_idx, melhor_score

candidatos_brutos = []

# 1. Mineração dos 29 PDFs locais (títulos, perguntas e procedimentos)
for pdf_path in sorted(PDFS_DIR.glob("*.pdf")):
    doc = fitz.open(pdf_path)
    # Usa também o próprio título do arquivo oficial como pista de intenção
    titulo_doc = re.sub(r"[-_]+", " ", pdf_path.stem)
    candidatos_brutos.append((f"Manual ou documento sobre {titulo_doc}", f"pdf_titulo:{pdf_path.name}"))

    for page in doc:
        for linha in page.get_text("text").splitlines():
            limpa = " ".join(linha.split()).strip()
            if not (18 <= len(limpa) <= 130):
                continue
            eh_pergunta = limpa.endswith("?") or re.match(
                r"^(como|qual|quais|onde|quem|quando|o que|preciso|posso)\b", limpa.casefold()
            )
            eh_titulo_secao = (
                re.match(r"^(\d+(\.\d+)*\s*[-–.]?\s+)?[A-ZÁÉÍÓÚÂÊÔÃÕÇ][A-ZÁÉÍÓÚÂÊÔÃÕÇ\s/–-]{12,}$", limpa)
                and not re.search(r"\d{2}/\d{2}/\d{4}", limpa)
            )
            if eh_pergunta or eh_titulo_secao:
                consulta = limpa if eh_pergunta else f"Informações sobre {limpa.title()}"
                candidatos_brutos.append((consulta, f"pdf_secao:{pdf_path.name}"))

# 2. Mineração do Sitemap oficial da PUC-Campinas (com fallback seguro)
sitemaps = [
    "https://www.puc-campinas.edu.br/sitemap_index.xml",
    "https://www.puc-campinas.edu.br/sitemap.xml",
    "https://vestibular.puc-campinas.edu.br/sitemap_index.xml",
]
urls_sitemap = []
for sm_url in sitemaps:
    try:
        req = Request(sm_url, headers={"User-Agent": "Mozilla/5.0 (Dor-Academic-Crawler)"})
        with urlopen(req, timeout=8) as resp:
            xml_bytes = resp.read()
        root = ET.fromstring(xml_bytes)
        for loc in root.iter():
            if loc.tag.endswith("loc") and loc.text and loc.text.startswith("http"):
                urls_sitemap.append(loc.text.strip())
    except Exception:
        continue

# Expande sitemaps filhos caso tenha vindo um sitemap_index
sitemaps_filhos = [u for u in urls_sitemap if u.endswith(".xml")][:6]
for filho in sitemaps_filhos:
    try:
        req = Request(filho, headers={"User-Agent": "Mozilla/5.0 (Dor-Academic-Crawler)"})
        with urlopen(req, timeout=8) as resp:
            root = ET.fromstring(resp.read())
        for loc in root.iter():
            if loc.tag.endswith("loc") and loc.text and not loc.text.endswith(".xml"):
                urls_sitemap.append(loc.text.strip())
    except Exception:
        continue

for u in dict.fromkeys(urls_sitemap):
    if u.endswith(".xml"):
        continue
    partes = [p for p in unquote(urlsplit(u).path).split("/") if p]
    if partes:
        slug_legivel = " ".join(partes[-2:]).replace("-", " ")
        if len(slug_legivel) >= 8:
            candidatos_brutos.append((f"Quero acessar {slug_legivel}", "sitemap_puc"))

# 3. Filtrar por confiança e isolamento estrito de Validação/Teste
vistos = set()
minerados = []
for consulta, origem in candidatos_brutos:
    chave = " ".join(normalizar_tokens(consulta))
    if not chave or chave in vistos:
        continue
    idx, score = casar_destino(consulta)
    if idx != -1 and idx not in urls_bloqueadas and score >= 0.32:
        vistos.add(chave)
        minerados.append({
            "consulta": consulta,
            "alvo_idx": idx,
            "alvo_texto": catalogo[idx]["texto"],
            "score_alinhamento": round(score, 4),
            "origem": origem,
        })

OUT_PATH.write_text(json.dumps(minerados, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"Total de candidatos brutos inspecionados: {len(candidatos_brutos)}")
print(f"Pares reais alinhados para treino (fora de Val/Teste): {len(minerados)}")
for exemplo in minerados[:10]:
    print(f"  [{exemplo['score_alinhamento']:.2f}] ({exemplo['origem']}) {exemplo['consulta']} -> {exemplo['alvo_texto']}")
