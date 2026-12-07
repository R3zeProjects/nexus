/* Nexus Code — Local Model Manager, Tool Readiness Matrix & HuggingFace Downloader */

window.StudioModels = (() => {
  let catFilter = "all";

  async function render({ sbTitle, sbActions, sbContent, stage }) {
    const app = window.NexusApp;
    sbTitle.textContent = "LOCAL MODEL STATUS";

    const btnScan = document.createElement("button");
    btnScan.className = "mini-btn";
    btnScan.textContent = "↻ Scan";
    btnScan.onclick = async () => {
      await app.api("/api/models/scan", { method: "POST", body: "{}" });
      await app.refreshSystem();
      app.toast("Local model folders rescanned", "ok");
      render({ sbTitle, sbActions, sbContent, stage });
    };
    sbActions.appendChild(btnScan);

    const summary = await app.api("/api/models");
    const tools = summary.tools || {};
    const models = summary.models || [];
    const catalog = summary.catalog || [];
    const llm = summary.llm_server || {};
    const downloads = summary.downloads || {};

    // Sidebar: Tool Readiness Matrix
    sbContent.innerHTML = `<div class="field-label" style="margin-top:0">TOOL REQUIREMENTS</div>`;
    Object.entries(tools).forEach(([k, info]) => {
      const el = document.createElement("div");
      el.className = "list-item";
      el.style.flexDirection = "column";
      el.style.alignItems = "flex-start";
      el.innerHTML = `
        <div class="row-between" style="width:100%">
          <span style="font-size:12px;font-weight:600">${app.escapeHtml(info.label)}</span>
          <span class="pill-tag" style="color:${info.ready ? "var(--green)" : "var(--amber)"}">${info.ready ? "READY" : "NEEDS " + (info.kind || "").toUpperCase()}</span>
        </div>
        <div style="font-size:10px;color:var(--text-muted);margin-top:2px">${app.escapeHtml(info.detail || "")}</div>
      `;
      sbContent.appendChild(el);
    });

    // Main Stage: LLM Server Control + Detected Models + Download Catalog
    stage.innerHTML = `
      <div class="studio-toolbar">
        <div class="row">
          <strong>📦 Local Models &amp; Hardware Fit</strong>
          <span class="pill-tag">GPU: ${summary.hardware?.vram_total_gb || 0} GB VRAM · RAM: ${summary.hardware?.ram_total_gb || 0} GB</span>
        </div>
        <div class="row">
          <span class="pill-tag" style="color:${llm.online ? "var(--green)" : "var(--amber)"}">LLM Server: ${llm.online ? "ONLINE" : "OFFLINE"}</span>
          <button class="btn-primary btn-sm" id="mod-start-llm">▶ Start Local LLM (LM Studio)</button>
        </div>
      </div>
      <div style="padding:16px 20px;overflow-y:auto;display:flex;flex-direction:column;gap:16px;">
        <div class="asset-card" style="border-color:var(--accent)">
          <strong>🎯 Best Model Picker for Your Task</strong>
          <div class="row" style="margin-top:6px">
            <input type="text" id="mod-task-q" placeholder="Describe your task (e.g. coding Python, emotional voiceover, 3D glass mesh, short video, music)..." />
            <button class="btn-primary btn-sm" id="mod-task-btn">Recommend</button>
          </div>
          <div id="mod-task-out" style="margin-top:8px;display:flex;flex-direction:column;gap:5px;"></div>
        </div>

        <div class="asset-card">
          <strong>🌐 Local vs Cloud Execution Routing (per Modality)</strong>
          <div class="asset-meta">Choose Local (nexus-simple / nexus-image / offline models), Cloud (OpenAI-compatible API), or Auto fallback.</div>
          <div class="grid-2" style="margin-top:8px;">
            ${["llm","image","video","model3d","tts","stt","depth"].map((k) => {
              const cur = summary.execution_modes?.[k] || "local";
              return `<div class="row-between" style="padding:6px 8px;background:#16161b;border:1px solid var(--border);border-radius:5px">
                <span style="font-size:12px;font-weight:600">${k.toUpperCase()}</span>
                <select class="em-select" data-em="${k}" style="width:120px">
                  <option value="local" ${cur==="local"?"selected":""}>Local</option>
                  <option value="cloud" ${cur==="cloud"?"selected":""}>Cloud API</option>
                  <option value="auto" ${cur==="auto"?"selected":""}>Auto</option>
                </select>
              </div>`;
            }).join("")}
          </div>
        </div>

        <div class="asset-card">
          <strong>✅ Detected Local Models (${models.length})</strong>
          <div class="asset-meta">Scanned: ${(summary.roots || []).join(" · ")}</div>
          <div style="display:flex;flex-direction:column;gap:6px;margin-top:8px;" id="mod-detected-list"></div>
        </div>

        <div class="asset-card">
          <div class="row-between" style="flex-wrap:wrap;gap:6px">
            <strong>⬇ Top PC-Runnable Models Catalog (HuggingFace Direct Links + 1-Click Download)</strong>
            <div class="row" style="flex-wrap:wrap">
              ${["all","llm","image","video","model3d","tts","audio","stt","depth"].map((k) => `<button class="mini-btn cat-flt" data-cf="${k}" style="${catFilter===k?"border-color:var(--cyan);color:#fff":""}">${k.toUpperCase()}</button>`).join("")}
            </div>
          </div>
          <div class="asset-meta" style="margin-top:4px">Download target: ${app.escapeHtml(summary.download_dir || "")}</div>
          <div style="display:flex;flex-direction:column;gap:6px;margin-top:8px;" id="mod-catalog-list"></div>
        </div>
      </div>
    `;

    document.getElementById("mod-task-btn").onclick = async () => {
      const q = document.getElementById("mod-task-q").value.trim();
      if (!q) return;
      const res = await app.api("/api/models/recommend", { method: "POST", body: JSON.stringify({ task: q }) });
      const out = document.getElementById("mod-task-out");
      out.innerHTML = `<div class="asset-meta">Category: <b>${res.kind.toUpperCase()}</b> · ${app.escapeHtml(res.reason)}</div>` +
        (res.recommendations || []).map((r, i) => `
          <div class="row-between" style="padding:6px 8px;background:#141418;border:1px solid var(--border);border-radius:5px">
            <div><b>#${i + 1} ${app.escapeHtml(r.name)}</b> <span class="pill-tag">${r.size_gb} GB</span> <span class="pill-tag">${r.installed ? "INSTALLED" : (r.fits_hardware ? "FITS PC" : "HEAVY")}</span></div>
            <div class="row">
              <a class="btn-secondary btn-sm" href="${app.escapeHtml(r.source_url)}" target="_blank" rel="noopener" style="text-decoration:none">🔗 HF</a>
              ${r.installed
                ? `<button class="btn-primary btn-sm rec-use" data-k="${r.kind}" data-id="${app.escapeHtml(r.installed_id)}">Use</button>`
                : (r.downloadable ? `<button class="btn-primary btn-sm rec-dl" data-cid="${r.catalog_id}">⬇ Download</button>` : "")}
            </div>
          </div>`).join("");
      out.querySelectorAll(".rec-use").forEach((b) => {
        b.onclick = async () => {
          await app.api("/api/models/select", { method: "POST", body: JSON.stringify({ kind: b.dataset.k, model_id: b.dataset.id }) });
          app.toast("Selected best model for task", "ok");
          render({ sbTitle, sbActions, sbContent, stage });
        };
      });
      out.querySelectorAll(".rec-dl").forEach((b) => {
        b.onclick = async () => {
          await app.api("/api/models/download", { method: "POST", body: JSON.stringify({ catalog_id: b.dataset.cid }) });
          app.toast("Started download from HuggingFace", "info");
          render({ sbTitle, sbActions, sbContent, stage });
        };
      });
    };

    stage.querySelectorAll(".em-select").forEach((sel) => {
      sel.onchange = async () => {
        await app.api("/api/config", { method: "POST", body: JSON.stringify({ execution_modes: { [sel.dataset.em]: sel.value } }) });
        await app.refreshSystem();
        app.toast(`${sel.dataset.em.toUpperCase()} routing set to ${sel.value.toUpperCase()}`, "ok");
        render({ sbTitle, sbActions, sbContent, stage });
      };
    });

    document.getElementById("mod-start-llm").onclick = async () => {
      const btn = document.getElementById("mod-start-llm");
      btn.disabled = true;
      btn.textContent = "⏳ Starting LM Studio + loading model...";
      try {
        const res = await app.api("/api/models/llm/start", { method: "POST", body: "{}" });
        app.toast(res.ok ? `Local LLM ready: ${res.model}` : (res.error || "Failed to start LLM"), res.ok ? "ok" : "err");
        await app.refreshSystem();
        render({ sbTitle, sbActions, sbContent, stage });
      } catch (err) {
        app.toast(err.message, "err");
      } finally {
        btn.disabled = false;
      }
    };

    const detList = document.getElementById("mod-detected-list");
    models.forEach((m) => {
      const active = summary.selected?.[m.kind] === m.id;
      const row = document.createElement("div");
      row.className = "row-between";
      row.style.cssText = "padding:8px;background:#16161b;border:1px solid var(--border);border-radius:6px;";
      row.innerHTML = `
        <div>
          <div><b>[${m.kind.toUpperCase()}]</b> ${app.escapeHtml(m.name)} <span class="pill-tag">${m.size_gb} GB</span> <span class="pill-tag" style="color:${m.fits ? "var(--green)" : "var(--red)"}">${m.fits ? "FITS" : "TOO BIG"}</span></div>
          <div class="asset-meta">${app.escapeHtml(m.backend)} · License: ${app.escapeHtml(m.license)} · ${app.escapeHtml(m.fit_reason)}</div>
        </div>
        <button class="btn-secondary btn-sm" ${active || !m.fits ? "disabled" : ""} data-sel-kind="${m.kind}" data-sel-id="${app.escapeHtml(m.id)}">${active ? "✓ Active" : "Use"}</button>
      `;
      row.querySelector("button").onclick = async () => {
        await app.api("/api/models/select", { method: "POST", body: JSON.stringify({ kind: m.kind, model_id: m.id }) });
        await app.refreshSystem();
        app.toast(`Selected ${m.name} for ${m.kind}`, "ok");
        render({ sbTitle, sbActions, sbContent, stage });
      };
      detList.appendChild(row);
    });

    stage.querySelectorAll(".cat-flt").forEach((b) => {
      b.onclick = () => { catFilter = b.dataset.cf; render({ sbTitle, sbActions, sbContent, stage }); };
    });

    const catList = document.getElementById("mod-catalog-list");
    catalog.filter((c) => catFilter === "all" || c.kind === catFilter).forEach((c) => {
      const dl = downloads[c.id];
      const installed = models.some((m) => m.catalog_id === c.id);
      const row = document.createElement("div");
      row.className = "row-between";
      row.style.cssText = "padding:8px;background:#16161b;border:1px solid var(--border);border-radius:6px;";
      const hfUrl = c.source_url || (c.hf_repo ? `https://huggingface.co/${c.hf_repo}` : "");
      row.innerHTML = `
        <div>
          <div><b>[${c.kind.toUpperCase()}]</b> ${app.escapeHtml(c.name)} <span class="pill-tag">${c.size_gb} GB</span> <span class="pill-tag">min ${c.min_vram_gb}G VRAM</span> <span class="pill-tag" style="color:${c.commercial_ok ? "var(--green)" : "var(--amber)"}">${app.escapeHtml(c.license)}</span></div>
          <div class="asset-meta">${app.escapeHtml(c.hf_repo || "")} ${c.note ? "· " + app.escapeHtml(c.note) : ""} ${dl ? "· Status: " + dl.state + (dl.error ? " (" + dl.error + ")" : "") : ""}</div>
        </div>
        <div class="row" style="flex-shrink:0">
          ${hfUrl ? `<a class="btn-secondary btn-sm" href="${app.escapeHtml(hfUrl)}" target="_blank" rel="noopener" style="text-decoration:none">🔗 HuggingFace</a>` : ""}
          ${c.downloadable
            ? `<button class="btn-primary btn-sm" ${installed || dl?.state === "running" ? "disabled" : ""} data-dl="${c.id}">${installed ? "✓ Installed" : (dl?.state === "running" ? "⏳ Downloading..." : "⬇ Download")}</button>`
            : `<span class="pill-tag">Import via LM Studio</span>`}
        </div>
      `;
      const dlBtn = row.querySelector("[data-dl]");
      if (dlBtn) {
        dlBtn.onclick = async () => {
          await app.api("/api/models/download", { method: "POST", body: JSON.stringify({ catalog_id: c.id }) });
          app.toast(`Started download: ${c.name}`, "info");
          render({ sbTitle, sbActions, sbContent, stage });
        };
      }
      catList.appendChild(row);
    });
  }

  return { render };
})();
