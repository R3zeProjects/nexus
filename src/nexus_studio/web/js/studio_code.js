/* Nexus Code — VS Code-style Code IDE (Explorer, Multi-Tab Editor, Search, Git & AI Actions) */

window.StudioCode = (() => {
  let openTabs = []; // [{ path, name, content, dirty }]
  let activePath = "";
  let sidebarTab = "files"; // files | search | git | plan | test | deploy

  async function render({ sbTitle, sbActions, sbContent, stage }) {
    const app = window.NexusApp;
    sbTitle.textContent = "CODE WORKSPACE";

    [
      ["files", "📁", "Files"],
      ["symbols", "ƒ", "AST Outline"],
      ["search", "🔍", "Search"],
      ["git", "⎇", "Git & Diff"],
      ["plan", "📋", "Plan"],
      ["test", "🧪", "Test & Lint"],
      ["deploy", "🚀", "Build & Deploy"],
    ].forEach(([t, icon, title]) => {
      const b = document.createElement("button");
      b.className = `mini-btn ${sidebarTab === t ? "active" : ""}`;
      b.textContent = icon;
      b.title = title;
      b.onclick = () => { sidebarTab = t; render({ sbTitle, sbActions, sbContent, stage }); };
      sbActions.appendChild(b);
    });

    if (sidebarTab === "files") {
      await renderExplorer(sbContent, stage);
    } else if (sidebarTab === "symbols") {
      await renderSymbols(sbContent);
    } else if (sidebarTab === "search") {
      renderSearch(sbContent, stage);
    } else if (sidebarTab === "git") {
      await renderGit(sbContent);
    } else if (sidebarTab === "plan") {
      await renderPlan(sbContent);
    } else if (sidebarTab === "test") {
      renderTestLint(sbContent);
    } else {
      renderDeploy(sbContent);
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

  async function renderSymbols(sbContent) {
    const app = window.NexusApp;
    if (!activePath) {
      sbContent.innerHTML = `<div class="asset-meta">Open a file to inspect its AST classes &amp; functions.</div>`;
      return;
    }
    const res = await app.api(`/api/code/symbols?path=${encodeURIComponent(activePath)}`);
    const syms = res.symbols || [];
    sbContent.innerHTML = `<div class="field-label" style="margin-top:0">ƒ SYMBOLS (${syms.length})</div>`;
    syms.forEach((s) => {
      const el = document.createElement("div");
      el.className = "tree-item";
      el.innerHTML = `<span>${s.kind === "class" ? "🔷" : "🔹"} ${app.escapeHtml(s.name)}</span><span class="pill-tag">:${s.line}</span>`;
      el.onclick = () => {
        const ta = document.getElementById("code-textarea");
        if (!ta) return;
        const lines = ta.value.split("\n");
        const pos = lines.slice(0, s.line - 1).join("\n").length;
        ta.focus();
        ta.setSelectionRange(pos, pos);
        ta.scrollTop = Math.max(0, (s.line - 5) * 20);
      };
      sbContent.appendChild(el);
    });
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

  async function renderPlan(sbContent) {
    const app = window.NexusApp;
    const plan = await app.api("/api/code/plan");
    sbContent.innerHTML = `
      <div class="field-label" style="margin-top:0">📋 ENGINEERING PLAN (PLAN.md)</div>
      <textarea id="plan-editor" rows="14" style="font-family:var(--font-mono);font-size:11px">${app.escapeHtml(plan.content || "")}</textarea>
      <div class="row" style="margin-top:6px">
        <button class="btn-primary btn-sm" id="plan-save" style="flex:1">💾 Save PLAN.md</button>
        <button class="btn-secondary btn-sm" id="plan-ai">✨ AI Plan</button>
      </div>
    `;
    document.getElementById("plan-save").onclick = async () => {
      await app.api("/api/code/plan", { method: "POST", body: JSON.stringify({ content: document.getElementById("plan-editor").value }) });
      app.toast("Saved PLAN.md", "ok");
    };
    document.getElementById("plan-ai").onclick = () => app.askCopilot("Review this project and draft a concise step-by-step architecture, testing, and deployment PLAN.md.");
  }

  function renderTestLint(sbContent) {
    const app = window.NexusApp;
    sbContent.innerHTML = `
      <div class="field-label" style="margin-top:0">🧪 AUTOMATED TEST RUNNER</div>
      <input type="text" id="test-cmd" placeholder="Auto-detect (unittest / npm test)" />
      <div class="row" style="margin-top:6px">
        <button class="btn-primary btn-sm" id="btn-run-tests" style="flex:1">▶ Run Tests</button>
        <button class="btn-secondary btn-sm" id="btn-run-lint">🔎 Lint</button>
      </div>
      <pre id="test-out" style="margin-top:8px;font-size:11px;max-height:300px;overflow:auto;background:#141417;padding:8px;border-radius:5px;white-space:pre-wrap">Ready to run tests or syntax checks.</pre>
    `;
    const out = document.getElementById("test-out");
    document.getElementById("btn-run-tests").onclick = async () => {
      out.textContent = "Running tests...";
      const res = await app.api("/api/code/test", { method: "POST", body: JSON.stringify({ command: document.getElementById("test-cmd").value }) });
      out.textContent = `$ ${res.command}\n${res.stdout || ""}\n${res.stderr || ""}`;
      app.toast(res.ok ? "Tests passed!" : "Tests failed", res.ok ? "ok" : "err");
    };
    document.getElementById("btn-run-lint").onclick = async () => {
      out.textContent = "Checking Python syntax...";
      const res = await app.api("/api/code/lint", { method: "POST", body: "{}" });
      out.textContent = res.ok
        ? `OK: Checked ${res.checked_files} Python files — 0 syntax errors.`
        : `Errors (${res.errors.length}):\n` + res.errors.map((e) => `${e.path}: ${e.error}`).join("\n");
      app.toast(res.ok ? `Lint passed (${res.checked_files} files)` : "Lint found errors", res.ok ? "ok" : "err");
    };
  }

  function renderDeploy(sbContent) {
    const app = window.NexusApp;
    sbContent.innerHTML = `
      <div class="field-label" style="margin-top:0">🚀 BUILD &amp; DEPLOY</div>
      <select id="dep-target">
        <option value="build_wheel">Build Python Wheel (dist/)</option>
        <option value="scaffold_docker">Scaffold Dockerfile</option>
        <option value="scaffold_ci">Scaffold GitHub Actions CI (.yml)</option>
        <option value="git_push">Git Push to Origin</option>
        <option value="custom">Custom Deploy Command</option>
      </select>
      <input type="text" id="dep-cmd" placeholder="Custom command (optional)" style="margin-top:6px" />
      <button class="btn-primary btn-sm" id="dep-run" style="width:100%;margin-top:8px">🚀 Execute Action</button>
      <pre id="dep-out" style="margin-top:8px;font-size:11px;max-height:260px;overflow:auto;background:#141417;padding:8px;border-radius:5px;white-space:pre-wrap">Select a build or deploy action above.</pre>
    `;
    const out = document.getElementById("dep-out");
    document.getElementById("dep-run").onclick = async () => {
      out.textContent = "Running deploy action...";
      const res = await app.api("/api/code/deploy", {
        method: "POST",
        body: JSON.stringify({
          target: document.getElementById("dep-target").value,
          command: document.getElementById("dep-cmd").value,
        }),
      });
      out.textContent = `${res.stdout || ""}\n${res.stderr || ""}`;
      app.toast(res.ok ? "Deploy action completed" : "Deploy action failed", res.ok ? "ok" : "err");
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
