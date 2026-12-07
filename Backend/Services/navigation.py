import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import torch

from Models.navigation_contract import NavigationAction
from Models.navigation_model import (
    CHECKPOINT_PATH, CHECKPOINT_VERSION, CLARIFICATION, INFORMATION,
    NavigationMLP, encode_requests,
)


@dataclass(frozen=True)
class Destination:
    title: str
    url: str
    terms: tuple[str, ...]


# Os destinos são páginas institucionais. A saída da rede é apenas o seu identificador.
DESTINATIONS = {
    'vestibular': Destination(
        'Vestibular e inscrições', 'https://vestibular.puc-campinas.edu.br/',
        ('vestibular', 'inscricao', 'inscricoes', 'inscrever', 'inscrevo', 'ingresso', 'processo seletivo'),
    ),
    'graduacao': Destination(
        'Cursos de graduação', 'https://www.puc-campinas.edu.br/graduacao/',
        ('curso', 'cursos', 'graduacao', 'bacharelados', 'licenciaturas', 'formacoes'),
    ),
    'bolsas': Destination(
        'Bolsas e financiamentos', 'https://www.puc-campinas.edu.br/financiamento-bolsas/',
        ('bolsa', 'bolsas', 'financiamento', 'fies', 'prouni', 'credito estudantil', 'descontos'),
    ),
    'contatos': Destination(
        'Contatos oficiais', 'https://www.puc-campinas.edu.br/relacionamento/',
        ('contato', 'contatos', 'atendimento', 'telefones', 'telefone', 'fale conosco'),
    ),
    'manual_candidato': Destination(
        'Manual do Candidato', 'https://vestibular.puc-campinas.edu.br/manual-do-candidato/',
        ('manual do candidato', 'guia do candidato', 'manual do vestibular', 'guia do vestibular'),
    ),
    'area_aluno': Destination(
        'Área do Aluno', 'https://login.sis.puc-campinas.edu.br/login?layoutEnvLabel=',
        ('area do aluno', 'area logada', 'portal do aluno', 'portal academico', 'lyceum', 'login de aluno'),
    ),
}

APPROVED_HOSTS = frozenset((
    'www.puc-campinas.edu.br', 'vestibular.puc-campinas.edu.br', 'login.sis.puc-campinas.edu.br',
))
LABELS = (*DESTINATIONS, INFORMATION, CLARIFICATION)
OPEN_REQUEST = re.compile(
    r'^(?:(?:dor|por favor|ola|oi|voce) )*(?:(?:pode|poderia|consegue|quero) )?'
    r'(?:me )?(?:abra|abre|abrir|acesse|acessa|acessar|entre|entrar|va|vai|ir|'
    r'leve|leva|levar|navegue|mostre|mostra|mostrar|ver|inscrever|direcione|manda|mande)\b'
    r'|^onde (?:eu )?(?:me inscrevo|posso me inscrever|acesso|entro)\b'
)
REFUSAL_TO_OPEN = re.compile(r'\b(?:nao|sem) (?:me )?(?:abra|abre|abrir|navegar|acessar|acesse|redirecionar|leva|leve)\b')
INFORMATION_REQUEST = re.compile(
    r'\b(?:mostra|mostre|mostrar|ver) (?:como|quais|quanto|quando|se|em texto|o telefone|o prazo)\b'
)
MULTIPLE_DESTINATIONS = re.compile(r'\b(?:ou|simultaneamente|de uma vez)\b')
ASK_FOR_DESTINATION = 'Qual página da PUC-Campinas você quer abrir?'


@dataclass(frozen=True)
class NavigationDecision:
    response: str
    action: NavigationAction | None = None


def normalize_request(text: str) -> str:
    ascii_text = unicodedata.normalize('NFKD', text.casefold()).encode('ascii', 'ignore').decode('ascii')
    return ' '.join(re.findall(r'[a-z0-9]+', ascii_text))


def is_open_request(query: str) -> bool:
    text = normalize_request(query)
    return bool(OPEN_REQUEST.search(text) and not REFUSAL_TO_OPEN.search(text)
                and not INFORMATION_REQUEST.search(text)
                and '://' not in query and 'www.' not in query.casefold())


def navigation_policy(
    query: str, probabilities: torch.Tensor, minimum_score: float, minimum_margin: float,
) -> NavigationDecision | None:
    if not is_open_request(query):
        return None
    text = f' {normalize_request(query)} '
    matches = {
        name: max((len(term.split()) for term in dest.terms if f' {term} ' in text), default=0)
        for name, dest in DESTINATIONS.items()
    }
    strongest = max(matches.values())
    if not strongest or (sum(length > 0 for length in matches.values()) > 1 and MULTIPLE_DESTINATIONS.search(text)):
        return NavigationDecision(ASK_FOR_DESTINATION)

    # O modelo escolhe entre rotas mencionadas e as opções de responder ou esclarecer.
    candidates = [label for label in LABELS if label not in DESTINATIONS or matches[label] == strongest]
    weights = probabilities[[LABELS.index(label) for label in candidates]]
    scores, indices = (weights / weights.sum()).topk(2)
    label = candidates[int(indices[0])]
    if label == INFORMATION:
        return None

    destination = DESTINATIONS.get(label)
    if (destination and float(scores[0]) >= minimum_score
            and float(scores[0] - scores[1]) >= minimum_margin):
        target = urlsplit(destination.url)
        if target.scheme != 'https' or target.netloc not in APPROVED_HOSTS:
            raise ValueError('Destino do catálogo fora do portal autorizado.')
        return NavigationDecision(
            f'Vou abrir {destination.title}.',
            NavigationAction(destination_id=label, url=destination.url),
        )
    return NavigationDecision(ASK_FOR_DESTINATION)


class VoiceNavigator:
    def __init__(self, encoder, model: NavigationMLP, minimum_score: float, minimum_margin: float):
        self.encoder = encoder
        self.model = model.eval()
        self.minimum_score = minimum_score
        self.minimum_margin = minimum_margin

    @torch.inference_mode()
    def resolve(self, query: str) -> NavigationDecision | None:
        if not is_open_request(query):
            return None
        scores = self.model(encode_requests(self.encoder, [query])).softmax(dim=1)[0]
        return navigation_policy(query, scores, self.minimum_score, self.minimum_margin)


def load_voice_navigator(encoder, checkpoint_path: Path = CHECKPOINT_PATH) -> VoiceNavigator:
    checkpoint = torch.load(checkpoint_path, weights_only=True, map_location='cpu')
    if checkpoint['format_version'] != CHECKPOINT_VERSION or tuple(checkpoint['labels']) != LABELS:
        raise ValueError('Checkpoint de navegação incompatível com o catálogo.')
    input_size = encoder.get_embedding_dimension()
    if checkpoint['embedding_size'] != input_size:
        raise ValueError('Dimensão do encoder incompatível com a rede de navegação.')
    model = NavigationMLP(input_size, checkpoint['hidden_size'], len(LABELS))
    model.load_state_dict(checkpoint['weights'])
    return VoiceNavigator(encoder, model, checkpoint['minimum_score'], checkpoint['minimum_margin'])
