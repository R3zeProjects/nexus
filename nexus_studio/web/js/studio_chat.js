/* Nexus Code — Chat & NexusMemory Studio */

window.StudioChat = (() => {
  let activeThreadId = "";

  async function render({ sbTitle, sbActions, sbContent, stage }) {
    const app = window.NexusApp;
    sbTitle.textContent = "CHATS & NEXUS MEMORY";

    const btnNew = document.createElement("button");
    btnNew.className = "mini-btn";
    btnNew.textContent = "+ New";
    btnNew.onclick = async () => {
      const th = await app.api("/api/chat/threads", {
        method: "POST",
        body: JSON.stringify({ title: "New Chat" }),
      });
      activeThreadId = th.id;
      render({ sbTitle, sbActions, sbContent, stage });
    };
    sbActions.appendChild(btnNew);

    const threadsRes = await app.api("/api/chat/threads");
    let threads = threadsRes.threads || [];
    if (!threads.length) {
      const th = await app.api("/api/chat/threads", {
        method: "POST",
        body: JSON.stringify({ title: "Welcome Chat" }),
      });
      threads = [th];
    }
    if (!activeThreadId || !threads.some((t) => t.id === activeThreadId)) {
      activeThreadId = threads[0].id;
    }

    // Sidebar: Thread list + NexusMemory fact injector
    const listWrap = document.createElement("div");
    threads.forEach((t) => {
      const el = document.createElement("div");
      el.className = `list-item ${t.id === activeThreadId ? "active" : ""}`;
      el.innerHTML = `<span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">💬 ${app.escapeHtml(t.title)}</span>`;
      const del = document.createElement("button");
      del.className = "mini-btn";
      del.textContent = "✕";
      del.onclick = async (e) => {
        e.stopPropagation();
        await app.api("/api/chat/delete", { method: "POST", body: JSON.stringify({ id: t.id }) });
        if (activeThreadId === t.id) activeThreadId = "";
        render({ sbTitle, sbActions, sbContent, stage });
      };
      el.appendChild(del);
      el.onclick = () => { activeThreadId = t.id; render({ sbTitle, sbActions, sbContent, stage }); };
      listWrap.appendChild(el);
    });
    sbContent.appendChild(listWrap);

    // NexusMemory Box
    const memBox = document.createElement("div");
    memBox.style.marginTop = "14px";
    memBox.style.borderTop = "1px solid var(--border)";
    memBox.style.paddingTop = "10px";
    memBox.innerHTML = `
      <div class="row-between"><span class="field-label" style="margin:0">🧠 NEXUS MEMORY</span><span class="pill-tag" id="mem-badge">checking</span></div>
      <div class="row" style="margin-top:6px">
        <input type="text" id="mem-ingest-input" placeholder="Save permanent fact..." />
        <button class="btn-secondary btn-sm" id="mem-ingest-btn">+</button>
      </div>
      <div id="mem-facts" style="margin-top:8px;font-size:11px;color:var(--text-muted);max-height:180px;overflow-y:auto;"></div>
    `;
    sbContent.appendChild(memBox);

    const loadMem = async () => {
      try {
        const m = await app.api("/api/chat/memory");
        document.getElementById("mem-badge").textContent = m.enabled ? "ACTIVE" : "OFF";
        const factsEl = document.getElementById("mem-facts");
        factsEl.innerHTML = (m.facts || []).length
          ? m.facts.map((f) => `<div style="padding:3px 0;border-bottom:1px solid #2a2a32">• ${app.escapeHtml(JSON.stringify(f))}</div>`).join("")
          : "<i>No stored facts yet.</i>";
      } catch {}
    };
    loadMem();

    document.getElementById("mem-ingest-btn").onclick = async () => {
      const v = document.getElementById("mem-ingest-input").value.trim();
      if (!v) return;
      await app.api("/api/chat/memory/ingest", { method: "POST", body: JSON.stringify({ text: v }) });
      document.getElementById("mem-ingest-input").value = "";
      app.toast("Fact saved to NexusMemory", "ok");
      loadMem();
    };

    // Main Chat Stage
    const personas = {
      default: "You are Nexus Code, an expert AI software engineer and multimodal creative director. Be concise, accurate, and practical.",
      architect: "You are a Principal Systems Architect. Design clean, scalable, zero-bloat architectures with clear trade-offs and milestones.",
      coder: "You are a Senior Software Engineer. Write clean, bug-free, production-ready code with clear error handling and minimal dependencies.",
      director: "You are a Visual & Audio Prompt Director. Craft vivid, detailed prompts for Image, Video, Music, and 3D generation.",
      qa: "You are a QA & Reliability Engineer. Find edge cases, race conditions, and write strict automated unit and integration tests.",
    };
    const thread = await app.api(`/api/chat/thread?id=${encodeURIComponent(activeThreadId)}`);
    stage.innerHTML = `
      <div class="chat-wrap">
        <div class="studio-toolbar">
          <div class="row">
            <strong>💬 ${app.escapeHtml(thread.title)}</strong>
            <select id="chat-persona" style="width:155px;padding:3px 6px;font-size:11px">
              <option value="default">Role: General</option>
              <option value="architect">Role: Architect</option>
              <option value="coder">Role: Code Engineer</option>
              <option value="director">Role: Prompt Director</option>
              <option value="qa">Role: QA &amp; Tests</option>
            </select>
            <span class="pill-tag">${app.escapeHtml(app.state.system?.config?.llm_model || "local-model")}</span>
          </div>
          <div class="row">
            <button class="btn-secondary btn-sm" id="chat-quick-img">🎨 -> Image</button>
            <button class="btn-secondary btn-sm" id="chat-quick-3d">🧊 -> 3D</button>
            <button class="btn-secondary btn-sm" id="chat-export-md">⬇ Export .md</button>
            <button class="btn-secondary btn-sm" id="chat-open-settings">⚙ Provider</button>
          </div>
        </div>
        <div class="chat-messages" id="chat-messages"></div>
        <form class="chat-composer" id="chat-form">
          <textarea id="chat-input" rows="2" placeholder="Ask Nexus Code anything... (Shift+Enter for newline, Enter to send)"></textarea>
          <button type="submit" class="btn-primary" id="chat-send-btn">Send ↵</button>
        </form>
      </div>
    `;

    const msgBox = document.getElementById("chat-messages");
    if (!(thread.messages || []).length) {
      msgBox.innerHTML = `
        <div class="msg assistant">
          <strong>Welcome to Nexus Code (nexus-studio)</strong> — your MIT-licensed Universal AI IDE & Creative Studio.<br/><br/>
          • <b>💬 Chat</b>: Streams from any free local/cloud OpenAI-compatible server (LM Studio, Ollama, llama.cpp, vLLM, OpenRouter, Groq) with persistent <b>NexusMemory</b>.<br/>
          • <b>&lt;/&gt; Code</b>: Explorer, Tabs, Search, Git, Integrated Terminal & AI Copilot.<br/>
          • <b>🎨 Image / 🎬 Video / 🎵 Audio / 🧊 3D</b>: Full multimodal creation, editing & export.
        </div>`;
    } else {
      thread.messages.forEach((m) => {
        const el = document.createElement("div");
        el.className = `msg ${m.role}`;
        el.textContent = m.content;
        msgBox.appendChild(el);
      });
    }
    msgBox.scrollTop = msgBox.scrollHeight;

    const inp = document.getElementById("chat-input");
    inp.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        document.getElementById("chat-form").dispatchEvent(new Event("submit"));
      }
    });

    document.getElementById("chat-export-md").onclick = () => {
      const md = (thread.messages || []).map((m) => `### ${m.role.toUpperCase()}\n\n${m.content}\n`).join("\n---\n\n");
      const blob = new Blob([md], { type: "text/markdown" });
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `${(thread.title || "chat").replace(/[^a-z0-9_-]/gi, "_")}.md`;
      a.click();
    };
    document.getElementById("chat-open-settings").onclick = () => app.switchMode("settings");
    document.getElementById("chat-quick-img").onclick = () => {
      window.StudioImage.prefillPrompt = inp.value.trim();
      app.switchMode("image");
    };
    document.getElementById("chat-quick-3d").onclick = () => {
      window.Studio3D.prefillPrompt = inp.value.trim();
      app.switchMode("3d");
    };

    document.getElementById("chat-form").onsubmit = async (e) => {
      e.preventDefault();
      const text = inp.value.trim();
      if (!text) return;
      inp.value = "";
      const uEl = document.createElement("div");
      uEl.className = "msg user";
      uEl.textContent = text;
      msgBox.appendChild(uEl);

      const aEl = document.createElement("div");
      aEl.className = "msg assistant";
      aEl.textContent = "Thinking...";
      msgBox.appendChild(aEl);
      msgBox.scrollTop = msgBox.scrollHeight;

      const sendBtn = document.getElementById("chat-send-btn");
      sendBtn.disabled = true;
      try {
        await app.streamChatToElement(activeThreadId, text, aEl, app.state.activeFile);
      } catch (err) {
        aEl.textContent = `Error: ${err.message}`;
      } finally {
        sendBtn.disabled = false;
        msgBox.scrollTop = msgBox.scrollHeight;
      }
    };
  }

  return { render };
})();
