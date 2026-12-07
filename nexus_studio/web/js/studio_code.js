/* Nexus Code — VS Code-style Code IDE (Explorer, Multi-Tab Editor, Search, Git & AI Actions) */

window.StudioCode = (() => {
  let openTabs = []; // [{ path, name, content, dirty }]
  let activePath = "";
  let sidebarTab = "files"; // files | search | git

  async function render({ sbTitle, sbActions, sbContent, stage }) {
    const app = window.NexusApp;
    sbTitle.textContent = "CODE WORKSPACE";

    ["files", "search", "git"].forEach((t) => {
      const b = document.createElement("button");
      b.className = `mini-btn ${sidebarTab === t ? "active" : ""}`;
      b.textContent = t === "files" ? "📁" : t === "search" ? "🔍" : "⎇";
      b.title = t.toUpperCase();
      b.onclick = () => { sidebarTab = t; render({ sbTitle, sbActions, sbContent, stage }); };
      sbActions.appendChild(b);
    });

    if (sidebarTab === "files") {
      await renderExplorer(sbContent, stage);
    } else if (sidebarTab === "search") {
      renderSearch(sbContent, stage);
    } else {
      await renderGit(sbContent);
    }

    renderEditorStage(stage);
  }

  async function renderExplorer(sbContent, stage) {
    const app = window.NexusApp;
    const ctrl = document.createElement("div");
    ctrl.className = "row";
    ctrl.style.marginBottom = "8px";
    ctrl.innerHTML = `
      <button class="btn-secondary btn-sm" id="btn-new-file">+ File</button>
      <button class="btn-secondary btn-sm" id="btn-new-dir">+ Folder</button>
    `;
    sbContent.appendChild(ctrl);

    document.getElementById("btn-new-file").onclick = async () => {
      const name = prompt("New file path (relative to workspace):");
      if (!name) return;
      await app.api("/api/code/create", { method: "POST", body: JSON.stringify({ path: name, is_dir: false }) });
      await openFile(name, stage);
      app.switchMode("code");
    };
    document.getElementById("btn-new-dir").onclick = async () => {
      const name = prompt("New folder path:");
      if (!name) return;
      await app.api("/api/code/create", { method: "POST", body: JSON.stringify({ path: name, is_dir: true }) });
      app.switchMode("code");
    };

    const data = await app.api("/api/code/tree");
    const treeWrap = document.createElement("div");

    function buildNodes(nodes, container) {
      nodes.forEach((n) => {
        const row = document.createElement("div");
        row.className = `tree-item ${n.path === activePath ? "active" : ""}`;
        row.innerHTML = `<span>${n.is_dir ? "📂" : "📄"} ${app.escapeHtml(n.name)}</span>`;
        if (n.is_dir) {
          const kids = document.createElement("div");
          kids.className = "tree-children hidden";
          buildNodes(n.children || [], kids);
          row.onclick = () => kids.classList.toggle("hidden");
          container.appendChild(row);
          container.appendChild(kids);
        } else {
          row.onclick = () => openFile(n.path, stage);
          container.appendChild(row);
        }
      });
    }
    buildNodes(data.tree || [], treeWrap);
    sbContent.appendChild(treeWrap);
  }

  function renderSearch(sbContent, stage) {
    const app = window.NexusApp;
    sbContent.innerHTML = `
      <div class="row"><input type="text" id="code-search-inp" placeholder="Search in files..." /><button class="btn-primary btn-sm" id="code-search-btn">Go</button></div>
      <div id="code-search-results" style="margin-top:8px;"></div>
    `;
    const runSearch = async () => {
      const q = document.getElementById("code-search-inp").value.trim();
      if (!q) return;
      const res = await app.api(`/api/code/search?q=${encodeURIComponent(q)}`);
      const out = document.getElementById("code-search-results");
      out.innerHTML = "";
      (res.matches || []).forEach((m) => {
        const el = document.createElement("div");
        el.className = "list-item";
        el.style.flexDirection = "column";
        el.style.alignItems = "flex-start";
        el.innerHTML = `<strong style="font-size:11px;color:var(--cyan)">${app.escapeHtml(m.path)}:${m.line}</strong><span style="font-size:11px;color:var(--text-muted)">${app.escapeHtml(m.preview)}</span>`;
        el.onclick = () => openFile(m.path, stage);
        out.appendChild(el);
      });
    };
    document.getElementById("code-search-btn").onclick = runSearch;
    document.getElementById("code-search-inp").onkeydown = (e) => { if (e.key === "Enter") runSearch(); };
  }

  async function renderGit(sbContent) {
    const app = window.NexusApp;
    const st = await app.api("/api/code/git/status");
    sbContent.innerHTML = `
      <div style="margin-bottom:8px">Branch: <span class="pill-tag">${app.escapeHtml(st.branch || "none")}</span></div>
      <input type="text" id="git-commit-msg" placeholder="Commit message..." />
      <button class="btn-primary btn-sm" id="git-commit-btn" style="width:100%;margin-top:6px;">Commit All Changes</button>
      <div style="margin-top:10px;font-size:11px;color:var(--text-muted)">Changed files (${(st.files || []).length}):</div>
      <div id="git-files" style="margin-top:4px;"></div>
    `;
    const list = document.getElementById("git-files");
    (st.files || []).forEach((f) => {
      const el = document.createElement("div");
      el.className = "tree-item";
      el.innerHTML = `<span><b style="color:var(--amber)">${app.escapeHtml(f.status)}</b> ${app.escapeHtml(f.path)}</span>`;
      list.appendChild(el);
    });
    document.getElementById("git-commit-btn").onclick = async () => {
      const msg = document.getElementById("git-commit-msg").value.trim();
      if (!msg) return app.toast("Enter a commit message", "err");
      const res = await app.api("/api/code/git/commit", { method: "POST", body: JSON.stringify({ message: msg }) });
      app.toast(res.ok ? "Git commit succeeded" : (res.stderr || "Commit failed"), res.ok ? "ok" : "err");
      app.switchMode("code");
    };
  }

  async function openFile(relPath, stage) {
    const app = window.NexusApp;
    const existing = openTabs.find((t) => t.path === relPath);
    if (!existing) {
      const f = await app.api(`/api/code/file?path=${encodeURIComponent(relPath)}`);
      openTabs.push({ path: f.path, name: f.name, content: f.content, dirty: false });
    }
    activePath = relPath;
    const tab = openTabs.find((t) => t.path === activePath);
    app.state.activeFile = tab ? { path: tab.path, content: tab.content } : null;
    renderEditorStage(stage);
  }

  function renderEditorStage(stage) {
    const app = window.NexusApp;
    const tab = openTabs.find((t) => t.path === activePath);

    stage.innerHTML = `
      <div class="editor-tabs" id="ed-tabs"></div>
      <div class="ed-toolbar">
        <div class="row">
          <span style="font-family:var(--font-mono);font-size:12px;color:var(--text-muted)">${tab ? app.escapeHtml(tab.path) : "Select a file from Explorer"}</span>
        </div>
        <div class="row">
          <button class="btn-primary btn-sm" id="ed-save" ${!tab ? "disabled" : ""}>💾 Save (Ctrl+S)</button>
          <button class="btn-secondary btn-sm" id="ed-run" ${!tab ? "disabled" : ""}>▶ Run</button>
          <button class="btn-secondary btn-sm" id="ed-ai-explain" ${!tab ? "disabled" : ""}>✨ Explain</button>
          <button class="btn-secondary btn-sm" id="ed-ai-refactor" ${!tab ? "disabled" : ""}>🛠 Refactor</button>
          <button class="btn-secondary btn-sm" id="ed-ai-tests" ${!tab ? "disabled" : ""}>🧪 Write Tests</button>
        </div>
      </div>
      <div class="code-area-wrap">
        <div class="code-gutter" id="code-gutter">1</div>
        <textarea class="code-textarea" id="code-textarea" spellcheck="false" placeholder="// Open any file in the workspace or click + File to start coding..."></textarea>
      </div>
    `;

    const tabsBar = document.getElementById("ed-tabs");
    openTabs.forEach((t) => {
      const el = document.createElement("div");
      el.className = `ed-tab ${t.path === activePath ? "active" : ""}`;
      el.innerHTML = `<span>${t.dirty ? "● " : ""}${app.escapeHtml(t.name)}</span>`;
      const x = document.createElement("span");
      x.textContent = "✕";
      x.style.opacity = "0.6";
      x.onclick = (e) => {
        e.stopPropagation();
        openTabs = openTabs.filter((it) => it.path !== t.path);
        if (activePath === t.path) activePath = openTabs[0]?.path || "";
        renderEditorStage(stage);
      };
      el.appendChild(x);
      el.onclick = () => { activePath = t.path; renderEditorStage(stage); };
      tabsBar.appendChild(el);
    });

    const ta = document.getElementById("code-textarea");
    const gutter = document.getElementById("code-gutter");

    function updateGutter() {
      const lines = ta.value.split("\n").length;
      gutter.textContent = Array.from({ length: lines }, (_, i) => i + 1).join("\n");
    }

    if (tab) {
      ta.value = tab.content;
      updateGutter();
    } else {
      ta.disabled = true;
    }

    ta.onscroll = () => { gutter.scrollTop = ta.scrollTop; };
    ta.oninput = () => {
      if (!tab) return;
      tab.content = ta.value;
      tab.dirty = true;
      app.state.activeFile = { path: tab.path, content: tab.content };
      updateGutter();
    };
    ta.onkeydown = async (e) => {
      if (e.key === "Tab") {
        e.preventDefault();
        const s = ta.selectionStart;
        ta.value = ta.value.slice(0, s) + "    " + ta.value.slice(ta.selectionEnd);
        ta.selectionStart = ta.selectionEnd = s + 4;
        ta.oninput();
      } else if (e.ctrlKey && e.key.toLowerCase() === "s") {
        e.preventDefault();
        await saveCurrent();
      }
    };

    async function saveCurrent() {
      if (!tab) return;
      await app.api("/api/code/file", {
        method: "POST",
        body: JSON.stringify({ path: tab.path, content: ta.value }),
      });
      tab.dirty = false;
      app.toast(`Saved ${tab.path}`, "ok");
      renderEditorStage(stage);
    }

    document.getElementById("ed-save").onclick = saveCurrent;
    document.getElementById("ed-run").onclick = () => {
      if (!tab) return;
      if (tab.path.endsWith(".py")) app.runInTerminal(`python "${tab.path}"`);
      else if (tab.path.endsWith(".js")) app.runInTerminal(`node "${tab.path}"`);
      else app.runInTerminal(`Get-Content "${tab.path}" | Select-Object -First 30`);
    };
    document.getElementById("ed-ai-explain").onclick = () => app.askCopilot(`Explain the architecture and logic of ${tab.path}.`);
    document.getElementById("ed-ai-refactor").onclick = () => app.askCopilot(`Suggest clean refactoring and performance improvements for ${tab.path}.`);
    document.getElementById("ed-ai-tests").onclick = () => app.askCopilot(`Write thorough unit tests for ${tab.path}.`);
  }

  return { render };
})();
