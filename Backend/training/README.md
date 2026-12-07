# Navegação por voz no Dør

O Chrome envia a transcrição em português ao `POST /llm/chat`. O encoder multilíngue do backend representa o pedido e o MLP seleciona uma intenção e um destino do catálogo oficial. O coordenador segue o fluxo de informação para consultas como “Quais bolsas existem?”. Para um pedido claro de abertura, a resposta inclui uma ação que a extensão executa na própria aba.

## Rodar e verificar

Configure o Redis, `SECRET_KEY` e o `MODEL_AGENTE_NAME` conforme o [guia do backend](../tests/README.md). A partir de `Backend`, instale `requirements.txt` e rode `python main.py`. O checkpoint incluído é carregado no início do processo.

```bash
curl -sS -X POST http://127.0.0.1:8080/llm/chat \
  -H 'Content-Type: application/json' \
  -d '{"search":"Abra a página de bolsas","url":"https://www.puc-campinas.edu.br/"}'
```

Exemplo do campo de ação:

```json
{
  "type": "navigate",
  "destination_id": "bolsas",
  "url": "https://www.puc-campinas.edu.br/financiamento-bolsas/"
}
```

Para um pedido incompleto, o chat faz uma pergunta curta. Para uma consulta informativa, o chat retorna a resposta do coordenador com o histórico da conversa. A extensão usa `action` para distinguir a abertura de página da leitura da resposta.

## Reproduzir o treinamento

```bash
python -m training.train_navigation
python -m unittest discover -s tests
```

O treino usa exemplos rotulados por intenção e destino, seed 42 e MiniLM multilíngue com os pesos congelados. A validação seleciona o checkpoint e os limiares de abertura. Para rastrear uma execução no MLflow, instale `mlflow` e acrescente `--tracking-dir ./mlruns-voz` ao comando de treino. O relatório `navigation_evaluation.json` traz o hash dos dados, o hash dos pesos, as métricas e o identificador do run quando registrado.

## Piloto

Os exemplos incluídos são frases escritas de desenvolvimento. No piloto, associe um código de sessão a cada pedido transcrito, destino esperado, abertura observada, intervenção do moderador e tempo até chegar ao destino. Registre também se um aviso bloqueou a página e se a pessoa encontrou os controles. Ao preparar exemplos anotados para novo treino, mantenha as falas da mesma sessão na mesma partição e use o argumento `--examples`.
