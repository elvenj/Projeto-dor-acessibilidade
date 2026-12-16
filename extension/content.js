(() => {
  if (document.getElementById("dor-panel")) return;

  const WS_URL = "ws://localhost:8000/ws/elven_ext";
  let ws = null;
  let audioCtx = null;
  let micStream = null;
  let processor = null;
  let isRecording = false;
  let nextPlayTime = 0;
  let pageZoom = 100;

  // Injetar painel acessível no canto inferior direito
  const panel = document.createElement("aside");
  panel.id = "dor-panel";
  panel.setAttribute("aria-label", "Assistente Acessível Dør");
  panel.innerHTML = `
    <header>
      <h2>Dør • PUC-Campinas</h2>
      <button id="dor-btn-mic" aria-pressed="false">Voz</button>
    </header>
    <div class="dor-controls">
      <button id="dor-btn-contrast" class="secondary" title="Alternar Alto Contraste">Contraste</button>
      <button id="dor-btn-zoom" class="secondary" title="Ampliar Texto">A+</button>
      <button id="dor-btn-clean" class="secondary" title="Ocultar Pop-ups e Cookies">Limpar Ruído</button>
    </div>
    <div id="dor-target-card" role="alert" aria-live="assertive">
      <strong>Link Direto:</strong>
      <a id="dor-target-link" href="#"></a>
    </div>
    <div id="dor-log" aria-live="polite">Pronto. Clique em Voz ou digite abaixo.</div>
    <form id="dor-form">
      <input id="dor-input" type="text" placeholder="Ex.: Ciência de Dados ou PROACES" aria-label="Solicitação ao Dør" />
      <button type="submit">Ir</button>
    </form>
  `;
  document.body.appendChild(panel);

  const btnMic = document.getElementById("dor-btn-mic");
  const btnContrast = document.getElementById("dor-btn-contrast");
  const btnZoom = document.getElementById("dor-btn-zoom");
  const btnClean = document.getElementById("dor-btn-clean");
  const targetCard = document.getElementById("dor-target-card");
  const targetLink = document.getElementById("dor-target-link");
  const logBox = document.getElementById("dor-log");
  const form = document.getElementById("dor-form");
  const input = document.getElementById("dor-input");

  // 1. Controles de Acessibilidade Visual (derivados do Inclusive User Journey Map)
  btnContrast.onclick = () => {
    document.documentElement.classList.toggle("dor-high-contrast");
  };

  btnZoom.onclick = () => {
    pageZoom = pageZoom >= 140 ? 100 : pageZoom + 15;
    document.body.style.zoom = pageZoom + "%";
  };

  btnClean.onclick = () => {
    const seletoresRuido = [
      "[class*='cookie']", "[id*='cookie']",
      "[class*='lgpd']", "[id*='lgpd']",
      "[class*='popup']", "[id*='popup']",
      "[class*='modal']", ".cc-window"
    ];
    let removidos = 0;
    seletoresRuido.forEach((sel) => {
      document.querySelectorAll(sel).forEach((el) => {
        if (el.id !== "dor-panel" && !el.closest("#dor-panel")) {
          el.style.display = "none";
          removidos++;
        }
      });
    });
    logBox.textContent = `Ruído visual reduzido (${removidos} elementos ocultados).`;
  };

  // 2. Destaque direto do link vencedor no DOM da página aberta
  function destacarNoDOM(destino) {
    document.querySelectorAll(".dor-link-destacado").forEach((el) => el.classList.remove("dor-link-destacado"));

    targetLink.textContent = destino.texto;
    targetLink.href = destino.url;
    targetCard.style.display = "block";

    const alvoNorm = destino.url.replace(/\/$/, "").toLowerCase();
    const ancoraPagina = Array.from(document.querySelectorAll("a[href]")).find((a) => {
      const hrefNorm = a.href.replace(/\/$/, "").toLowerCase();
      return hrefNorm === alvoNorm || hrefNorm.includes(alvoNorm);
    });

    if (ancoraPagina) {
      ancoraPagina.classList.add("dor-link-destacado");
      ancoraPagina.scrollIntoView({ behavior: "smooth", block: "center" });
      ancoraPagina.focus();
    } else {
      targetLink.focus();
    }
  }

  // 3. Comunicação WebSocket bidirecional com o Back-end ADK
  function connectWS() {
    if (ws && ws.readyState === WebSocket.OPEN) return Promise.resolve();
    return new Promise((resolve) => {
      ws = new WebSocket(WS_URL);
      ws.onopen = resolve;
      ws.onmessage = (event) => {
        const msg = JSON.parse(event.data);
        if (msg.type === "agent_transcript") {
          logBox.textContent += msg.text;
          logBox.scrollTop = logBox.scrollHeight;
        } else if (msg.type === "interrupted") {
          nextPlayTime = audioCtx ? audioCtx.currentTime : 0;
        } else if (msg.type === "audio") {
          playPCM24k(msg.data);
        } else if (msg.type === "tool_action" && msg.payload?.destino) {
          destacarNoDOM(msg.payload.destino);
        }
      };
    });
  }

  function playPCM24k(b64) {
    if (!audioCtx) audioCtx = new AudioContext({ sampleRate: 24000 });
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const int16 = new Int16Array(bytes.buffer);
    const float32 = new Float32Array(int16.length);
    for (let i = 0; i < int16.length; i++) float32[i] = int16[i] / 32768;

    const buffer = audioCtx.createBuffer(1, float32.length, 24000);
    buffer.copyToChannel(float32, 0);
    const src = audioCtx.createBufferSource();
    src.buffer = buffer;
    src.connect(audioCtx.destination);
    const startAt = Math.max(audioCtx.currentTime, nextPlayTime);
    src.start(startAt);
    nextPlayTime = startAt + buffer.duration;
  }

  btnMic.onclick = async () => {
    if (isRecording) {
      isRecording = false;
      btnMic.textContent = "Voz";
      btnMic.classList.remove("recording");
      btnMic.setAttribute("aria-pressed", "false");
      if (processor) processor.disconnect();
      if (micStream) micStream.getTracks().forEach((t) => t.stop());
      return;
    }

    await connectWS();
    if (!audioCtx) audioCtx = new AudioContext({ sampleRate: 24000 });
    const recCtx = new AudioContext({ sampleRate: 16000 });
    micStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const source = recCtx.createMediaStreamSource(micStream);
    processor = recCtx.createScriptProcessor(2048, 1, 1);

    processor.onaudioprocess = (e) => {
      if (!isRecording || ws.readyState !== WebSocket.OPEN) return;
      const input = e.inputBuffer.getChannelData(0);
      const pcm16 = new Int16Array(input.length);
      for (let i = 0; i < input.length; i++) {
        pcm16[i] = Math.max(-32768, Math.min(32767, input[i] * 32768));
      }
      const b64 = btoa(String.fromCharCode(...new Uint8Array(pcm16.buffer)));
      ws.send(JSON.stringify({ type: "audio", data: b64 }));
    };

    source.connect(processor);
    processor.connect(recCtx.destination);
    isRecording = true;
    logBox.textContent = "";
    btnMic.textContent = "Parar";
    btnMic.classList.add("recording");
    btnMic.setAttribute("aria-pressed", "true");
  };

  form.onsubmit = async (e) => {
    e.preventDefault();
    const text = input.value.trim();
    if (!text) return;
    await connectWS();
    logBox.textContent = "";
    ws.send(JSON.stringify({ type: "text", data: text }));
    input.value = "";
  };
})();
