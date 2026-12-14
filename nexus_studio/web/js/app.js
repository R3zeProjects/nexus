/* Nexus Code — Core Workbench Controller, API Client, Terminal, Copilot & Command Palette */

window.NexusApp = (() => {
  const state = {
    mode: "chat",
    system: null,
    assets: [],
    activeFile: null, // { path, content }
    copilotThreadId: "",
  };

  async function api(url, opts = {}) {
    const res = await fetch(url, {
      headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
      ...opts,
    });
    const data = await res.json();
    if (!res.ok) {
      const err = new Error(data.error || `HTTP ${res.status}`);
      err.status = res.status;
      err.payload = data;
      throw err;
    }
    return data;
  }

  function handleError(err) {
    if (err?.payload?.model_required) {
      toast(`${err.message} — Opening 📦 Models...`, "err");
      setTimeout(() => switchMode("models"), 900);
    } else {
      toast(err?.message || String(err), "err");
    }
  }

  function toast(msg, kind = "info") {
    const el = document.createElement("div");
    el.className = `toast ${kind}`;
    el.textContent = msg;
    document.getElementById("toast-container").appendChild(el);
    logOutput(`[${kind.toUpperCase()}] ${msg}`);
    setTimeout(() => el.remove(), 3600);
  }

  function logOutput(line) {
    const box = document.getElementById("studio-log");
    if (!box) return;
    const ts = new Date().toLocaleTimeString();
    box.textContent += `[${ts}] ${line}\n`;
    box.scrollTop = box.scrollHeight;
  }

  function escapeHtml(s) {
    return String(s || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  }

  async function refreshSystem() {
    state.system = await api("/api/system");
    const t = state.system.telemetry || {};
    const c = state.system.config || {};
    document.getElementById("st-workspace").textContent = (t.workspace || "").split(/[\\/]/).pop() || "workspace";
    document.getElementById("st-gpu").textContent = t.gpu
      ? `GPU: ${t.gpu} (${t.vram_used_gb}/${t.vram_total_gb} GB)`
      : "GPU: CPU Mode";
    document.getElementById("st-ram").textContent = t.ram_total_gb
      ? `RAM: ${t.ram_used_gb}/${t.ram_total_gb} GB`
      : "RAM: --";
    document.getElementById("st-ssd").textContent = `SSD Free: ${t.ssd_free_gb || "--"} GB`;
    document.getElementById("st-spec").textContent = `Spec: ${c.image_spec || "nano"}`;
    try {
      const gs = await api("/api/code/git/status");
      document.getElementById("st-branch").textContent = gs.is_repo ? `⎇ ${gs.branch || "main"}` : "⎇ no-git";
    } catch {}
  }

  async function refreshAssets() {
    const res = await api("/api/assets");
    state.assets = res.assets || [];
    return state.assets;
  }

  function switchMode(mode) {
    state.mode = mode;
    document.querySelectorAll(".mode-pill, .act-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.mode === mode);
    });
    document.getElementById("st-mode").textContent = `◆ ${mode.toUpperCase()}`;

    const sbTitle = document.getElementById("sidebar-title");
    const sbActions = document.getElementById("sidebar-actions");
    const sbContent = document.getElementById("sidebar-content");
    const stage = document.getElementById("main-stage");
    sbActions.innerHTML = "";
    sbContent.innerHTML = "";
    stage.innerHTML = "";

    const renderers = {
      chat: window.StudioChat?.render,
      code: window.StudioCode?.render,
      image: window.StudioImage?.render,
      video: window.StudioVideo?.render,
      voice: window.StudioVoice?.render,
      audio: window.StudioAudio?.render,
      "3d": window.Studio3D?.render,
      models: window.StudioModels?.render,
      assets: window.StudioAssets?.render,
      settings: window.StudioSettings?.render,
    };
    if (renderers[mode]) {
      renderers[mode]({ sbTitle, sbActions, sbContent, stage });
    }
  }

  // --- Integrated Terminal ---
  function initTerminal() {
    const panel = document.getElementById("bottom-panel");
    const form = document.getElementById("term-form");
    const inp = document.getElementById("term-input");
    const out = document.getElementById("term-output");

    document.getElementById("btn-toggle-terminal").onclick = () => panel.classList.toggle("collapsed");
    document.getElementById("btn-close-panel").onclick = () => panel.classList.add("collapsed");
    document.getElementById("btn-clear-term").onclick = () => { out.textContent = ""; };

    document.querySelectorAll(".panel-tab").forEach((tab) => {
      tab.onclick = () => {
        document.querySelectorAll(".panel-tab").forEach((t) => t.classList.remove("active"));
        tab.classList.add("active");
        const which = tab.dataset.ptab;
        document.getElementById("panel-terminal").classList.toggle("hidden", which !== "terminal");
        document.getElementById("panel-jobs").classList.toggle("hidden", which !== "jobs");
        document.getElementById("panel-output").classList.toggle("hidden", which !== "output");
        if (which === "jobs") refreshJobsPanel();
      };
    });

    form.onsubmit = async (e) => {
      e.preventDefault();
      const cmd = inp.value.trim();
      if (!cmd) return;
      inp.value = "";
      out.textContent += `\n$ ${cmd}\n`;
      try {
        const res = await api("/api/code/terminal", {
          method: "POST",
          body: JSON.stringify({ command: cmd }),
        });
        if (res.stdout) out.textContent += res.stdout;
        if (res.stderr) out.textContent += res.stderr;
        out.scrollTop = out.scrollHeight;
      } catch (err) {
        out.textContent += `Error: ${err.message}\n`;
      }
    };
  }

  async function refreshJobsPanel() {
    const box = document.getElementById("jobs-list");
    if (!box) return;
    try {
      const res = await api("/api/v1/jobs");
      const jobs = res.jobs || [];
      box.textContent = jobs.length
        ? jobs.map((j) => `[${j.state}] ${j.mode}.${j.task} | tier=${j.quality_tier} | policy=${j.policy_hash} | ${j.elapsed_s}s | gate=${j.quality_report?.accepted ?? "-"}`).join("\n")
        : "No jobs recorded yet.";
    } catch {}
  }

  async function runInTerminal(cmd) {
    document.getElementById("bottom-panel").classList.remove("collapsed");
    document.getElementById("term-input").value = cmd;
    document.getElementById("term-form").dispatchEvent(new Event("submit"));
  }

  // --- Right AI Copilot Side Panel ---
  function initCopilot() {
    const panel = document.getElementById("copilot-panel");
    document.getElementById("btn-toggle-copilot").onclick = () => panel.classList.toggle("collapsed");
    document.getElementById("btn-close-copilot").onclick = () => panel.classList.add("collapsed");

    const form = document.getElementById("copilot-form");
    const inp = document.getElementById("copilot-input");
    const msgs = document.getElementById("copilot-messages");

    form.onsubmit = async (e) => {
      e.preventDefault();
      const text = inp.value.trim();
      if (!text) return;
      inp.value = "";
      await askCopilot(text);
    };

    window.NexusApp.askCopilot = async (text) => {
      panel.classList.remove("collapsed");
      const uEl = document.createElement("div");
      uEl.className = "msg user";
      uEl.textContent = text;
      msgs.appendChild(uEl);

      const aEl = document.createElement("div");
      aEl.className = "msg assistant";
      aEl.textContent = "...";
      msgs.appendChild(aEl);
      msgs.scrollTop = msgs.scrollHeight;

      if (!state.copilotThreadId) {
        const th = await api("/api/chat/threads", {
          method: "POST",
          body: JSON.stringify({ title: "Copilot Session" }),
        });
        state.copilotThreadId = th.id;
      }
      await streamChatToElement(state.copilotThreadId, text, aEl, state.activeFile);
      msgs.scrollTop = msgs.scrollHeight;
    };
  }

  async function streamChatToElement(threadId, message, targetEl, codeContext = null) {
    const resp = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        thread_id: threadId,
        message,
        code_context: codeContext,
      }),
    });
    const reader = resp.body.getReader();
    const decoder = new TextDecoder();
    let acc = "";
    let terminal = false;
    let buf = "";
    targetEl.textContent = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const parts = buf.split("\n\n");
      buf = parts.pop() || "";
      for (const p of parts) {
        if (!p.startsWith("data:")) continue;
        try {
          const ev = JSON.parse(p.slice(5).trim());
          if (ev.type === "interrupted" || ev.type === "error") {
            targetEl.textContent = (acc ? acc + "\n\n" : "") + ev.content;
            return null;
          }
          if (ev.type === "done") terminal = true;
          if (ev.type === "delta" || ev.type === "model_required") {
            acc += ev.content;
            targetEl.textContent = acc;
          }
        } catch {}
      }
    }
    if (!terminal) {
      targetEl.textContent = (acc ? acc + "\n\n" : "") + "Stream closed. Check the thread before retrying.";
      return null;
    }
    return acc;
  }

  // --- Command Palette ---
  function initCommandPalette() {
    const modal = document.getElementById("cmd-modal");
    const search = document.getElementById("cmd-search");
    const list = document.getElementById("cmd-list");

    const commands = [
      { label: "Mode: AI Chat & NexusMemory", kbd: "Ctrl+1", run: () => switchMode("chat") },
      { label: "Mode: Code IDE & Explorer", kbd: "Ctrl+2", run: () => switchMode("code") },
      { label: "Mode: Image & Inpaint Studio", kbd: "Ctrl+3", run: () => switchMode("image") },
      { label: "Mode: Video & Storyboard Studio", kbd: "Ctrl+4", run: () => switchMode("video") },
      { label: "Mode: Voiceover, Voice Changer & STT", kbd: "Ctrl+5", run: () => switchMode("voice") },
      { label: "Mode: Audio & Music Synth Studio", kbd: "Ctrl+6", run: () => switchMode("audio") },
      { label: "Mode: 3D Mesh & Depth Relief Studio", kbd: "Ctrl+7", run: () => switchMode("3d") },
      { label: "View: Local Models & Requirements", kbd: "", run: () => switchMode("models") },
      { label: "View: Unified Asset Library", kbd: "", run: () => switchMode("assets") },
      { label: "Settings: Providers, VRAM/RAM & SSD Cache", kbd: "Ctrl+,", run: () => switchMode("settings") },
      { label: "View: Toggle Integrated Terminal", kbd: "Ctrl+J", run: () => document.getElementById("bottom-panel").classList.toggle("collapsed") },
      { label: "View: Toggle Right AI Copilot", kbd: "Ctrl+Alt+B", run: () => document.getElementById("copilot-panel").classList.toggle("collapsed") },
      { label: "System: Refresh GPU/RAM Telemetry", kbd: "", run: () => refreshSystem().then(() => toast("Telemetry refreshed", "ok")) },
    ];

    function renderList(q = "") {
      const ql = q.toLowerCase();
      list.innerHTML = "";
      commands
        .filter((c) => c.label.toLowerCase().includes(ql))
        .forEach((c) => {
          const item = document.createElement("div");
          item.className = "cmd-item";
          item.innerHTML = `<span>${escapeHtml(c.label)}</span><span class="pill-tag">${c.kbd}</span>`;
          item.onclick = () => { modal.classList.add("hidden"); c.run(); };
          list.appendChild(item);
        });
    }

    function open() {
      modal.classList.remove("hidden");
      search.value = "";
      renderList("");
      search.focus();
    }

    document.getElementById("btn-cmd-palette").onclick = open;
    search.oninput = () => renderList(search.value);
    modal.onclick = (e) => { if (e.target === modal) modal.classList.add("hidden"); };

    document.addEventListener("keydown", (e) => {
      if (e.ctrlKey && e.shiftKey && e.key.toLowerCase() === "p") { e.preventDefault(); open(); }
      else if (e.key === "Escape") modal.classList.add("hidden");
      else if (e.ctrlKey && e.key.toLowerCase() === "j") { e.preventDefault(); document.getElementById("bottom-panel").classList.toggle("collapsed"); }
      else if (e.ctrlKey && e.altKey && e.key.toLowerCase() === "b") { e.preventDefault(); document.getElementById("copilot-panel").classList.toggle("collapsed"); }
      else if (e.ctrlKey && e.key === ",") { e.preventDefault(); switchMode("settings"); }
      else if (e.ctrlKey && ["1","2","3","4","5","6","7"].includes(e.key)) {
        e.preventDefault();
        switchMode(["chat","code","image","video","voice","audio","3d"][Number(e.key) - 1]);
      }
    });
  }

  async function boot() {
    document.querySelectorAll(".mode-pill, .act-btn").forEach((b) => {
      b.onclick = () => switchMode(b.dataset.mode);
    });
    initTerminal();
    initCopilot();
    initCommandPalette();
    await refreshSystem();
    await refreshAssets();
    switchMode("chat");
    setInterval(refreshSystem, 15000);
  }

  document.addEventListener("DOMContentLoaded", boot);

  return {
    state,
    api,
    handleError,
    toast,
    logOutput,
    escapeHtml,
    refreshSystem,
    refreshAssets,
    switchMode,
    runInTerminal,
    streamChatToElement,
    askCopilot: async () => {},
  };
})();
