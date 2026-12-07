/* Service worker conecta o backend local do Dør e gerencia os embeddings
   usados pelo guia de links na página. */

const DOR_CHAT = 'http://127.0.0.1:8080/llm/chat';
const DOR_DESTINATION_HOSTS = new Set([
  'www.puc-campinas.edu.br', 'vestibular.puc-campinas.edu.br', 'login.sis.puc-campinas.edu.br',
]);

function pucPage(value) {
  const page = new URL(value);
  if (page.protocol !== 'https:' || !page.hostname.endsWith('.puc-campinas.edu.br')) return null;
  return new URL(page.pathname, page.origin);
}

function approvedDestination(action) {
  if (action?.type !== 'navigate' || typeof action.url !== 'string') return null;
  try {
    const url = new URL(action.url);
    if (url.protocol === 'https:' && !url.port && !url.username && !url.password
        && DOR_DESTINATION_HOSTS.has(url.hostname)) return { ...action, url: url.href };
  } catch { /* URL inválida. */ }
  return null;
}

function requestChat(text, page, chatId) {
  return fetch(DOR_CHAT, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ search: text, url: page.href, ...(chatId ? { chat_id: chatId } : {}) }),
    signal: AbortSignal.timeout(25000),
  });
}

async function handleVoiceMessage(message, sender) {
  const tab = sender.tab?.id;
  const page = pucPage(sender.url);
  if (tab === undefined || sender.frameId !== 0 || !page) return { ok: false };
  const conversation = `dor-chat:${tab}`;
  const pending = `dor-arrival:${tab}`;
  const approved = `dor-approved:${tab}`;
  if (message.type === 'dor-voice-chat') {
    const query = typeof message.text === 'string' ? message.text.trim() : '';
    if (!query) return { ok: false };
    const stored = await chrome.storage.session.get(conversation);
    let reply = await requestChat(query, page, stored[conversation]);
    if (reply.status === 404 && stored[conversation]) reply = await requestChat(query, page);
    if (!reply.ok) return { ok: false };
    const result = await reply.json();
    if (typeof result.response !== 'string' || typeof result.chat_id !== 'string') return { ok: false };
    const action = approvedDestination(result.action);
    await chrome.storage.session.set({ [conversation]: result.chat_id, [approved]: action?.url ?? null });
    return { ok: true, response: result.response, action };
  }
  if (message.type === 'dor-voice-navigate') {
    const next = (await chrome.storage.session.get(approved))[approved];
    if (!next || next !== message.url) return { ok: false };
    const destination = pucPage(message.url);
    await chrome.storage.session.remove(approved);
    await chrome.storage.session.set({ [pending]: { page: destination.href, until: Date.now() + 30000 } });
    await chrome.tabs.update(tab, { url: next });
    return { ok: true };
  }
  const arrival = (await chrome.storage.session.get(pending))[pending];
  if (!arrival) return { ok: true, arrived: false };
  const arrived = arrival.until >= Date.now() && arrival.page === page.href;
  if (arrived || arrival.until < Date.now()) await chrome.storage.session.remove(pending);
  return { ok: true, arrived };
}

async function temOffscreen() {
  if (chrome.offscreen && chrome.offscreen.hasDocument) return chrome.offscreen.hasDocument();
  try {
    const ctxs = await chrome.runtime.getContexts({ contextTypes: ['OFFSCREEN_DOCUMENT'] });
    return Array.isArray(ctxs) && ctxs.length > 0;
  } catch { return false; }
}

let criando = null;
async function garantirOffscreen() {
  if (await temOffscreen()) return;
  if (!criando) {
    criando = chrome.offscreen.createDocument({
      url: 'offscreen.html',
      reasons: ['WORKERS'],
      justification: 'Rodar o modelo de embeddings (Transformers.js) para ranquear links por significado.',
    }).finally(() => { criando = null; });
  }
  return criando;
}

chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  if (['dor-voice-chat', 'dor-voice-navigate', 'dor-voice-arrival'].includes(msg?.type)) {
    handleVoiceMessage(msg, sender).then(sendResponse, () => sendResponse({ ok: false }));
    return true;
  }
  if (msg && msg.type === 'reia-rank-embed') {
    (async () => {
      try {
        await garantirOffscreen();
        sendResponse(await chrome.runtime.sendMessage({ type: 'reia-embed', texts: msg.texts }));
      } catch (e) {
        sendResponse({ ok: false, error: String(e && e.message || e) });
      }
    })();
    return true; // resposta assíncrona
  }
});

chrome.tabs.onRemoved.addListener((tab) => {
  chrome.storage.session.remove([`dor-chat:${tab}`, `dor-arrival:${tab}`, `dor-approved:${tab}`]);
});
