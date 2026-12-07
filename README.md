# Dør · Navegação por voz na PUC-Campinas

O sistema reúne o backend FastAPI do Dør e a extensão Chrome. A extensão envia a transcrição ao chat, lê a resposta e abre os destinos oficiais reconhecidos na mesma aba. O backend usa o contexto da conversa para responder dúvidas pelo RAG.

| Pasta | Conteúdo |
| --- | --- |
| `Backend/` | API, agentes, base documental, rede de navegação, checkpoint, treinamento e testes |
| `extension/` | Extensão Chrome e instruções de instalação |

## Iniciar o backend

Com o Redis em execução, abra um terminal na raiz do projeto.

```bash
cd Backend
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp -n .env.exemple .env
```

No `.env`, preencha `SECRET_KEY` com um valor local e configure o Redis. O endereço local usual é `REDIS_URL=redis://127.0.0.1:6379/0`. Configure `MODEL_AGENTE_NAME=Qwen/Qwen2.5-0.5B-Instruct` e `LLM_DEVICE=cpu` para usar a configuração da verificação da integração.

```bash
python main.py
```

Na primeira inicialização, o backend monta o índice do ChromaDB a partir dos PDFs incluídos. Os pesos do encoder e do modelo de linguagem são obtidos pelo carregador de modelos quando ainda não estiverem em cache. A extensão se conecta em `http://127.0.0.1:8080`.

## Carregar a extensão

Abra `chrome://extensions`, ative **Modo do desenvolvedor**, clique em **Carregar sem compactação** e selecione a pasta `extension/`. Com o backend ligado, abra a PUC-Campinas e diga ou digite **Abra a página de bolsas**.

## Código e evidências

- [Treino, teste e piloto](Backend/training/README.md)
- [Avaliação da RNA](Backend/training/navigation_evaluation.json)
- [Guia da extensão](extension/README.md)

A versão reunida vem do backend `8b87732` e da extensão `a508447`. Os arquivos fonte, o checkpoint e os PDFs fazem parte do projeto. O índice local do ChromaDB é gerado no ambiente de execução.
