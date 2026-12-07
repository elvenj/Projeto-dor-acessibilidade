from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL_ID = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
EMBEDDING_MODEL_REVISION = 'e8f8c211226b894fcb81acc59f3b34ba3efd5f42'

embedding_model = SentenceTransformer(
    EMBEDDING_MODEL_ID, revision=EMBEDDING_MODEL_REVISION,
)
