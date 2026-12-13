/* Nexus Code — Unified Asset Library & Settings / Provider / SSD Cache Manager */

window.StudioAssets = (() => {
  let filterKind = "";

  async function render({ sbTitle, sbActions, sbContent, stage }) {
    const app = window.NexusApp;
    sbTitle.textContent = "ASSET FILTERS";

    const kinds = [
      ["", "All Assets"],
      ["image", "🎨 Images"],
      ["video", "🎬 Videos"],
      ["audio", "🎵 Audio"],
      ["model3d", "🧊 3D Models"],
    ];
    kinds.forEach(([k, label]) => {
      const el = document.createElement("div");
      el.className = `list-item ${filterKind === k ? "active" : ""}`;
      el.textContent = label;
      el.onclick = () => { filterKind = k; render({ sbTitle, sbActions, sbContent, stage }); };
      sbContent.appendChild(el);
    });

    const items = (await app.refreshAssets()).filter((a) => !filterKind || a.kind === filterKind);
    stage.innerHTML = `
      <div class="studio-toolbar">
        <strong>🧩 Unified Project Assets (${items.length})</strong>
        <div class="row">
          <a class="btn-primary btn-sm" href="/api/assets/export_bundle" download style="text-decoration:none">📦 Export Project ZIP</a>
          <button class="btn-secondary btn-sm" id="assets-refresh">↻ Refresh</button>
        </div>
      </div>
      <div class="asset-grid" id="asset-grid"></div>
    `;
    document.getElementById("assets-refresh").onclick = () => render({ sbTitle, sbActions, sbContent, stage });

    const grid = document.getElementById("asset-grid");
    if (!items.length) {
      grid.innerHTML = `<div style="color:var(--text-muted)">No generated assets yet. Create Images, Videos, Audio, or 3D models to see them here!</div>`;
      return;
    }
    items.forEach((it) => {
      const card = document.createElement("div");
      card.className = "asset-card";
      let media = "";
      if (it.kind === "image" || (it.kind === "video" && !it.url.endsWith(".mp4"))) {
        media = `<img src="${it.url}" alt="${app.escapeHtml(it.title)}" />`;
      } else if (it.kind === "audio") {
        media = `<audio controls src="${it.url}" style="width:100%;height:34px"></audio>`;
      } else {
        media = `<div style="height:90px;display:flex;align-items:center;justify-content:center;font-size:32px;background:#141417;border-radius:5px">🧊</div>`;
      }
      card.innerHTML = `
        ${media}
        <div style="font-weight:600;font-size:12px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${app.escapeHtml(it.title)}</div>
        <div class="asset-meta">${it.kind.toUpperCase()} · ${(it.size_bytes / 1024).toFixed(1)} KB${it.content_hash ? ` · sha256:${it.content_hash.slice(0,8)}` : ""}</div>
        <div class="row-between">
          <a class="btn-secondary btn-sm" href="${it.url}" download style="text-decoration:none">⬇ Save</a>
          <button class="btn-danger btn-sm" data-del="${it.id}">Delete</button>
        </div>
      `;
      card.querySelector("[data-del]").onclick = async () => {
        await app.api("/api/assets/delete", { method: "POST", body: JSON.stringify({ id: it.id }) });
        app.toast("Asset deleted", "ok");
        render({ sbTitle, sbActions, sbContent, stage });
      };
      grid.appendChild(card);
    });
  }

  return { render };
})();

window.StudioSettings = (() => {
  async function render({ sbTitle, sbActions, sbContent, stage }) {
    const app = window.NexusApp;
    await app.refreshSystem();
    const sys = app.state.system || {};
    const cfg = sys.config || {};
    const providers = sys.providers || [];
    sbTitle.textContent = "FREE API PRESETS";

    providers.forEach((p) => {
      const el = document.createElement("div");
      el.className = "list-item";
      el.innerHTML = `<span style="font-size:12px">${app.escapeHtml(p.name)}</span>`;
      el.onclick = () => {
        document.getElementById("set-llm-url").value = p.base_url;
        document.getElementById("set-llm-key").value = p.api_key;
        document.getElementById("set-llm-model").value = p.model;
        app.toast(`Loaded preset: ${p.name}`, "info");
      };
      sbContent.appendChild(el);
    });

    const cache = await app.api("/api/image/cache");

    stage.innerHTML = `
      <div class="studio-toolbar">
        <strong>⚙ Nexus Code Settings (100% Commercial-Free MIT Stack)</strong>
        <button class="btn-primary btn-sm" id="set-save-btn">💾 Save Configuration</button>
      </div>
      <div style="padding:18px 24px;overflow-y:auto;max-width:860px;display:flex;flex-direction:column;gap:16px;">
        <div class="asset-card">
          <strong>🤖 LLM Provider (OpenAI-Compatible — LM Studio / Ollama / llama.cpp / vLLM / OpenRouter / Groq)</strong>
          <div class="grid-2">
            <div><label class="field-label">Base URL</label><input type="text" id="set-llm-url" value="${app.escapeHtml(cfg.llm_base_url)}" /></div>
            <div><label class="field-label">Model ID</label><input type="text" id="set-llm-model" value="${app.escapeHtml(cfg.llm_model)}" /></div>
          </div>
          <div class="grid-2">
            <div><label class="field-label">API Key</label><input type="password" id="set-llm-key" value="${app.escapeHtml(cfg.llm_api_key)}" /></div>
            <div style="display:flex;align-items:flex-end;gap:8px;">
              <button class="btn-secondary" id="set-test-llm">🔌 Test &amp; Discover Models</button>
              <label class="row" style="font-size:12px;cursor:pointer"><input type="checkbox" id="set-use-mem" ${cfg.use_nexus_memory ? "checked" : ""} style="width:auto" /> NexusMemory</label>
            </div>
          </div>
          <div id="set-llm-models" class="asset-meta"></div>
        </div>

        <div class="asset-card">
          <strong>🌐 Cloud OpenAI-Compatible API (used when a modality is set to Cloud or Auto)</strong>
          <div class="grid-2">
            <div><label class="field-label">Cloud Base URL</label><input type="text" id="set-cloud-url" value="${app.escapeHtml(cfg.cloud_base_url || "")}" /></div>
            <div><label class="field-label">Cloud API Key</label><input type="password" id="set-cloud-key" value="${app.escapeHtml(cfg.cloud_api_key || "")}" placeholder="sk-... / or-..." /></div>
          </div>
          <div class="grid-2">
            <div><label class="field-label">Cloud LLM Model</label><input type="text" id="set-cloud-llm" value="${app.escapeHtml(cfg.cloud_llm_model || "")}" /></div>
            <div><label class="field-label">Cloud Image Model</label><input type="text" id="set-cloud-img" value="${app.escapeHtml(cfg.cloud_image_model || "")}" /></div>
          </div>
        </div>

        <div class="asset-card">
          <strong>🎨 Image Studio &amp; Memory Budgets (nexus-image v0.3.0)</strong>
          <label class="field-label">Workspace Directory (Code IDE)</label>
          <input type="text" id="set-workspace" value="${app.escapeHtml(cfg.workspace_dir)}" />
          <label class="field-label">Z-Image-Turbo Model Directory</label>
          <input type="text" id="set-img-dir" value="${app.escapeHtml(cfg.image_model_dir)}" placeholder="e.g. C:\\models\\Z-Image-Turbo" />
          <div class="grid-2">
            <div><label class="field-label">Default Spec</label><input type="text" id="set-img-spec" value="${app.escapeHtml(cfg.image_spec)}" /></div>
            <div><label class="field-label">Default Mode</label><input type="text" id="set-img-mode" value="${app.escapeHtml(cfg.image_mode)}" /></div>
          </div>
          <div class="grid-2">
            <div><label class="field-label">Max VRAM (GB)</label><input type="number" id="set-vram" value="${cfg.max_vram_gb}" step="0.5" /></div>
            <div><label class="field-label">Max RAM (GB)</label><input type="number" id="set-ram" value="${cfg.max_ram_gb}" step="0.5" /></div>
          </div>
        </div>

        <div class="asset-card">
          <div class="row-between">
            <strong>💾 SSD `.nxsb` Slab Cache (${cache.count || 0} files · ${cache.total_gb || 0} GB)</strong>
            <button class="btn-danger btn-sm" id="set-prune-ssd">🧹 Prune Old Slabs (Keep 2)</button>
          </div>
          <div class="asset-meta" style="margin-top:6px;">
            ${(cache.files || []).map((f) => `<div>• ${app.escapeHtml(f.name)} — <b>${f.size_gb} GB</b></div>`).join("") || "No .nxsb slabs cached yet."}
          </div>
        </div>
      </div>
    `;

    document.getElementById("set-test-llm").onclick = async () => {
      const res = await app.api("/api/chat/models");
      const out = document.getElementById("set-llm-models");
      if (res.ok) {
        out.textContent = `Connected! Available models: ${res.models.join(", ") || "(none listed)"}`;
        if (res.models[0]) document.getElementById("set-llm-model").value = res.models[0];
        app.toast("LLM provider connected!", "ok");
      } else {
        out.textContent = `Could not reach ${res.base_url}: ${res.error}`;
        app.toast("Provider unreachable", "err");
      }
    };

    document.getElementById("set-save-btn").onclick = async () => {
      await app.api("/api/config", {
        method: "POST",
        body: JSON.stringify({
          llm_base_url: document.getElementById("set-llm-url").value.trim(),
          llm_model: document.getElementById("set-llm-model").value.trim(),
          llm_api_key: document.getElementById("set-llm-key").value.trim(),
          use_nexus_memory: document.getElementById("set-use-mem").checked,
          workspace_dir: document.getElementById("set-workspace").value.trim(),
          image_model_dir: document.getElementById("set-img-dir").value.trim(),
          image_spec: document.getElementById("set-img-spec").value.trim(),
          image_mode: document.getElementById("set-img-mode").value.trim(),
          max_vram_gb: Number(document.getElementById("set-vram").value),
          max_ram_gb: Number(document.getElementById("set-ram").value),
          cloud_base_url: document.getElementById("set-cloud-url").value.trim(),
          cloud_api_key: document.getElementById("set-cloud-key").value.trim(),
          cloud_llm_model: document.getElementById("set-cloud-llm").value.trim(),
          cloud_image_model: document.getElementById("set-cloud-img").value.trim(),
        }),
      });
      await app.refreshSystem();
      app.toast("Configuration saved!", "ok");
    };

    document.getElementById("set-prune-ssd").onclick = async () => {
      const res = await app.api("/api/image/cache/prune", {
        method: "POST",
        body: JSON.stringify({ keep_latest: 2 }),
      });
      app.toast(`Pruned ${(res.removed || []).length} slabs, freed ${res.freed_gb || 0} GB`, "ok");
      render({ sbTitle, sbActions, sbContent, stage });
    };
  }

  return { render };
})();
