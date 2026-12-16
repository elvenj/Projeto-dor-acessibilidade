import json
import math
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict

import torch
from dotenv import load_dotenv
from google import genai
from torch import nn
from torch.nn import functional as F

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent.parent
CATALOGO = json.loads((BASE_DIR / "data" / "catalogo_oficial.json").read_text(encoding="utf-8"))
CHECKPOINT = torch.load(BASE_DIR / "models" / "dor_top1.pt", map_location="cpu", weights_only=True)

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

_modelo = RedeNeuralDestinoDireto(dim_entrada=CHECKPOINT["dim_entrada"])
_modelo.load_state_dict(CHECKPOINT["pesos"])
_modelo.eval()
_emb_candidatos = CHECKPOINT["emb_candidatos"]
_genai_client = None

def _get_client() -> genai.Client:
    global _genai_client
    if _genai_client is None:
        _genai_client = genai.Client()
    return _genai_client

def _tokens(texto: str) -> set[str]:
    forma = unicodedata.normalize("NFKD", (texto or "").casefold())
    forma = "".join(c for c in forma if not unicodedata.combining(c))
    return {t for t in re.findall(r"[a-z0-9]+", forma) if len(t) >= 3}

def localizar_link_direto(intencao: str) -> Dict[str, Any]:
    """Localiza o único link institucional da PUC-Campinas mais relevante para a intenção do usuário.

    Args:
        intencao: Pedido falado ou digitado pelo usuário sobre cursos, bolsas, vestibular ou acessibilidade.

    Returns:
        Dicionário com o destino único vencedor, URL oficial e score de confiança.
    """
    try:
        res = _get_client().models.embed_content(model="gemini-embedding-001", contents=[intencao])
        q_emb = torch.tensor([res.embeddings[0].values], dtype=torch.float32)

        with torch.inference_mode():
            scores = _modelo(q_emb, _emb_candidatos)[0]
            probs = torch.softmax(scores, dim=0)
            idx = int(scores.argmax().item())
            confianca = round(float(probs[idx].item()), 4)
        modo = "rede_neural_top1"
    except Exception:
        # Fallback lexical automático se a cota diária do Free Tier estiver esgotada
        q_toks = _tokens(intencao)
        melhor_idx, melhor_score = 0, -1.0
        for i, item in enumerate(CATALOGO):
            c_toks = _tokens(item["descricao"])
            score = len(q_toks & c_toks) / max(1, len(q_toks))
            if score > melhor_score:
                melhor_score = score
                melhor_idx = i
        idx = melhor_idx
        confianca = round(melhor_score, 4)
        modo = "fallback_lexical"

    vencedor = CATALOGO[idx]
    return {
        "status": "link_encontrado",
        "modo": modo,
        "destino": {
            "texto": vencedor["texto"],
            "url": vencedor["url"],
            "confianca": confianca,
        },
        "acao_ui": "destacar_e_focar_link",
    }
