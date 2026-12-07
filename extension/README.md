# Extensão Dør — navegação por voz acessível

Controle flutuante para falar ou digitar uma tarefa no portal da PUC-Campinas. Na integração
de voz, a extensão envia o texto ao backend local do Dør e lê a resposta em português. Um
pedido de navegação com destino reconhecido abre a página oficial na mesma aba. O guia de
links da página também funciona como alternativa local.

## Instalar (modo desenvolvedor)

1. Abra `chrome://extensions` (Chrome, Edge ou Brave).
2. Ative **Modo do desenvolvedor**.
3. Clique em **Carregar sem compactação** e selecione esta pasta `extension/`.
4. (Opcional) fixe a extensão na barra.
5. Inicie o backend do Dør em `http://127.0.0.1:8080` para usar a navegação direta por voz.

## Usar

- Clique no **🎤** (canto inferior direito) ou pressione **Alt+V**.
- **Fale** ou **digite** *“Abra a página de bolsas”* para abrir o destino. Pressione **Esc** para cancelar enquanto o painel estiver aberto.
- Pergunte *“Quais bolsas existem?”* para ouvir uma resposta do backend.
- Quando o painel anunciar um aviso de cookies na chegada, use **Ir às opções de cookies** para focar o controle do portal e fazer sua escolha.
- No guia local, escolha uma das **até 4 opções** com mouse, toque ou teclas **1–4**. Siga o halo até o link. **Enter** abre e **Esc** cancela.

## Como ela escolhe o link (ranqueamento semântico)

Quando você diz o que procura, a extensão ordena os links da página por **similaridade de
significado**, não por palavras iguais — com um ranqueador **TF-IDF de n-gramas de caractere**
([`tfidf.js`](tfidf.js)) que roda **no navegador, sem modelo nem download**. Cada link é
representado por `texto + aria-label + title + heading da seção + caminho da URL`, o que resolve
botões com rótulo pobre ("Saiba mais").

Validado com links reais da PUC ([`../prototipos/classificador-elementos/`](https://github.com/GuiGuedes10/Dor-Residencia-Eldorado/tree/a508447e52db5d36260ebdc885d12075b3196172/prototipos/classificador-elementos/)):
**56% de acerto no topo‑1 vs 36% da interseção de palavras** (68% no top‑3). Demo interativa:
[`../docs/extension-ranker-demo.html`](https://github.com/GuiGuedes10/Dor-Residencia-Eldorado/blob/a508447e52db5d36260ebdc885d12075b3196172/docs/extension-ranker-demo.html).

> Sinônimos puros (*advogado* → Direito) são o limite do ranqueador leve. A **fase 2** (*experimental*)
> refina com **embeddings neurais** (`sentence-transformers` via **Transformers.js** num documento offscreen,
> 68% no protótipo): o TF-IDF aparece na hora e, quando o modelo responde, as opções são **reordenadas**.
> Para habilitar: `sh vendor/baixar.sh` (baixa a lib + ONNX Runtime, ~22 MB, não versionados) e recarregue a
> extensão; o modelo (~100 MB) baixa do HF na 1ª consulta. Sem isso, fica no TF-IDF — nada quebra.
> **Confirmado funcionando no Chrome.** Para a loja, versione os arquivos de `vendor/` (lojas não aceitam código remoto).

## Distribuição e binários (os três níveis)

A extensão **degrada com elegância**: funciona só com o código e melhora conforme os binários
(regeneráveis, por isso fora do Git) estiverem presentes.

| Nível | O que está presente | Ranqueador | Acerto (topo‑1 / top‑3) |
|---|---|---|---|
| 1 | só o código do repo | TF-IDF char-ngram ([`tfidf.js`](tfidf.js)) | 56% / 68% |
| 2 | + `sh vendor/baixar.sh` (~22 MB) | MiniLM multilíngue (baixa do HF na 1ª consulta) | 68% / 84% |
| 3 | + modelo fine-tunado vendorado (~113 MB) | encoder adaptado ao domínio PUC | testar no Chrome |

Cai de nível sozinha se faltar o de cima; o [`offscreen.js`](offscreen.js) loga qual modelo
carregou (`[REIA] modelo neural: …`) no console do documento offscreen.

**Como cada público obtém os binários:**

- **Desenvolvedores** (clonam para mexer) regeneram localmente — nível 2 com `sh vendor/baixar.sh`;
  nível 3 seguindo o deploy em
  [`../prototipos/classificador-elementos/README.md`](https://github.com/GuiGuedes10/Dor-Residencia-Eldorado/blob/a508447e52db5d36260ebdc885d12075b3196172/prototipos/classificador-elementos/README.md)
  (`exportar_onnx.py` → copiar para `vendor/modelo/reia-finetunado/`, renomeando o `.onnx` quantizado).
- **Usuários / demo** (só vão **usar**) recebem a pasta `extension/` **já empacotada** — um `.zip`
  ou um Release — e fazem só "Carregar sem compactação". Os binários vão dentro; nada se instala à parte.

**Por que não estão no Git:** `vendor/*.js|*.wasm` e `vendor/modelo/` são `gitignored` (regeneráveis),
e o `.onnx` custom tem ~113 MB — acima do limite de **100 MB/arquivo** do GitHub (precisaria de Git LFS).

**Montar o `.zip` distribuível** (inclui o que estiver em `vendor/` na hora — para um pacote leve,
deixe o nível 2 baixar o modelo sozinho e não vendorize o custom):

```bash
# na raiz do repo, com os binários já em extension/vendor/
zip -r dor-extension.zip extension -x '*/.DS_Store' '*/node_modules/*'
```

## As duas redes neurais

### 1. Classificador de tópicos — `models/intent.json`
MLP *bag-of-words* que mapeia a frase para um tópico (`vestibular`, `cursos`, `extensão`,
`concursos`, `bolsas`, `pós`, `contato`). É treinado fora da extensão:

```bash
cd ../voice-nav-cli
# edite training/intents.tsv  (uma linha por exemplo:  rótulo <TAB> frase)
npm run train                 # gera models/intent.json
cp models/intent.json ../extension/models/intent.json
```

### 2. Rede do "halo" — `nn.js` (treinável por você)
Estima, a cada movimento, o quanto você está "dando certo". Abra a **página de opções** da
extensão (ou `train.html`) e:

1. Clique **no alvo amarelo** de forma natural, várias vezes (30+ tentativas).
2. Clique em **Treinar com os dados coletados**.
3. O modelo fica salvo em `chrome.storage.local` e passa a colorir o halo nos sites.

Isso personaliza o guia para o seu jeito de mover o mouse — útil para tremor ou mira imprecisa.
Nada sai do navegador; dá para **Exportar dados (JSON)** e **Apagar dados** quando quiser.

## Arquivos

| Arquivo | O que faz |
|---|---|
| `manifest.json` | Manifest V3; permissões, content scripts, página de opções |
| `content.js` | Modal acessível + ranqueamento semântico dos links + modo guia (halo) |
| `tfidf.js` | Ranqueador semântico on-device (TF-IDF char-ngram, `ReiaRank.rank`) |
| `background.js` · `offscreen.html` · `offscreen.js` | Fase 2: modelo de embeddings neurais (Transformers.js) + relé |
| `nn.js` | Rede do halo (`features`/`predict`/`train`) e a **escala de cor** `color(w)` |
| `train.html` · `train.js` | Coleta e treino da rede do halo |
| `models/intent.json` | Pesos do classificador de tópicos |

## Acessibilidade

Modal grande, alvos de toque ≥ 48px, foco de teclado visível, contraste AA, escala de cor
segura para daltonismo e pistas além da cor. Detalhes e critérios WCAG em
[`../docs/ACESSIBILIDADE.md`](https://github.com/GuiGuedes10/Dor-Residencia-Eldorado/blob/a508447e52db5d36260ebdc885d12075b3196172/docs/ACESSIBILIDADE.md).

## Privacidade

Voz pela Web Speech API do navegador; dados de treino do halo só em `chrome.storage.local`.
Suas consultas e os links da página são processados **localmente** — nada é enviado a servidores
nossos, sem telemetria. Exceção (Fase 2): o **modelo** de embeddings é baixado uma vez do Hugging
Face e fica em cache no navegador; a inferência roda on-device. Ver [`../SECURITY.md`](https://github.com/GuiGuedes10/Dor-Residencia-Eldorado/blob/a508447e52db5d36260ebdc885d12075b3196172/SECURITY.md).
