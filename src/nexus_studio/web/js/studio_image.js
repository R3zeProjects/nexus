/* Nexus Code — Image Studio (Z-Image-Turbo v0.3.0 + Interactive Mask Inpainting + Filters) */

window.StudioImage = (() => {
  let currentAsset = null;
  let maskMode = false;
  let brushSize = 26;
  let isDrawing = false;

  async function render({ sbTitle, sbActions, sbContent, stage }) {
    const app = window.NexusApp;
    const sys = app.state.system || {};
    const cfg = sys.config || {};
    sbTitle.textContent = "IMAGE STUDIO";

    const images = (await app.refreshAssets()).filter((a) => a.kind === "image");
    if (!currentAsset && images.length) currentAsset = images[0];

    sbContent.innerHTML = `
      <label class="field-label">Prompt</label>
      <textarea id="img-prompt" rows="3" placeholder="Describe the photo, scene, or artwork...">${app.escapeHtml(window.StudioImage.prefillPrompt || "A futuristic neon cyberpunk café in Tokyo rain, 85mm photo")}</textarea>

      <div class="grid-2">
        <div>
          <label class="field-label">Profile Spec</label>
          <select id="img-spec">${(sys.image_specs || ["nano","ultra","fp8","max_speed"]).map((s) => `<option value="${s}" ${s === cfg.image_spec ? "selected" : ""}>${s}</option>`).join("")}</select>
        </div>
        <div>
          <label class="field-label">Task Mode</label>
          <select id="img-mode">${(sys.image_modes || ["photo","portrait","cinema","anime","concept"]).map((m) => `<option value="${m}" ${m === cfg.image_mode ? "selected" : ""}>${m}</option>`).join("")}</select>
        </div>
      </div>

      <div class="grid-2">
        <div><label class="field-label">Width</label><input type="number" id="img-w" value="768" step="64" min="256" max="1536" /></div>
        <div><label class="field-label">Height</label><input type="number" id="img-h" value="768" step="64" min="256" max="1536" /></div>
      </div>

      <div class="grid-2">
        <div><label class="field-label">Max VRAM (GB, blank=auto)</label><input type="number" id="img-vram" value="${cfg.max_vram_gb ?? ""}" placeholder="auto" step="0.5" min="2" max="24" /></div>
        <div><label class="field-label">Max RAM (GB, blank=auto)</label><input type="number" id="img-ram" value="${cfg.max_ram_gb ?? ""}" placeholder="auto" step="0.5" min="2" max="64" /></div>
      </div>

      <div class="grid-2">
        <div>
          <label class="field-label">Film Grade</label>
          <select id="img-grade">${(sys.image_grades || ["none","photoreal_film"]).map((g) => `<option value="${g}">${g}</option>`).join("")}</select>
        </div>
        <div><label class="field-label">Seed</label><input type="number" id="img-seed" value="${Math.floor(Math.random()*99999)}" /></div>
      </div>

      <label class="row" style="margin-top:8px;font-size:11px;cursor:pointer">
        <input type="checkbox" id="img-proc-only" style="width:auto" /> Instant Procedural Preview (CPU)
      </label>

      <div class="row" style="margin-top:10px">
        <button class="btn-primary" id="img-gen-btn" style="flex:1">✨ Generate</button>
        <button class="btn-secondary" id="img-batch-btn" title="Generate 2 seed variations">2x Batch</button>
      </div>

      <div style="margin-top:14px;border-top:1px solid var(--border);padding-top:10px;">
        <div class="field-label" style="margin-top:0">🖌 INPAINT / EDIT &amp; FILTERS</div>
        <div class="row" style="margin-bottom:6px">
          <button class="btn-secondary btn-sm" id="btn-toggle-mask" style="flex:1">🖌 Paint Mask: OFF</button>
          <button class="btn-secondary btn-sm" id="btn-clear-mask">Clear</button>
        </div>
        <label class="field-label">Edit / Inpaint Prompt</label>
        <input type="text" id="img-edit-prompt" placeholder="Add a glowing brass lantern..." />
        <div class="grid-2" style="margin-top:6px">
          <div><label class="field-label">Brightness</label><input type="range" id="flt-bright" min="0.5" max="1.6" step="0.05" value="1.0" /></div>
          <div><label class="field-label">Contrast</label><input type="range" id="flt-contrast" min="0.5" max="1.6" step="0.05" value="1.0" /></div>
        </div>
        <div class="grid-2">
          <div><label class="field-label">Saturation</label><input type="range" id="flt-sat" min="0.0" max="2.0" step="0.05" value="1.0" /></div>
          <div><label class="field-label">Sharpness</label><input type="range" id="flt-sharp" min="0.5" max="2.5" step="0.1" value="1.0" /></div>
        </div>
        <button class="btn-secondary" id="img-apply-edit" style="width:100%;margin-top:8px;">Apply Edit / Filters</button>
      </div>
    `;
    window.StudioImage.prefillPrompt = "";

    stage.innerHTML = `
      <div class="studio-stage">
        <div class="studio-toolbar">
          <div class="row">
            <strong>🎨 Image Canvas</strong>
            <span class="pill-tag" id="img-meta-badge">${currentAsset ? `${currentAsset.meta?.engine || "asset"}` : "Ready"}</span>
          </div>
          <div class="row">
            <label class="btn-secondary btn-sm" style="cursor:pointer">📤 Upload<input type="file" id="img-upload-inp" accept="image/*" class="hidden" /></label>
            <button class="btn-secondary btn-sm" id="img-upscale-btn">🔍 Upscale 2x</button>
            <button class="btn-secondary btn-sm" id="img-to-video">🎬 Animate → Video</button>
            <a class="btn-secondary btn-sm" id="img-download" download style="text-decoration:none">⬇ Download</a>
          </div>
        </div>
        <div class="studio-canvas-area">
          <div class="canvas-stack" id="img-canvas-stack">
            ${currentAsset
              ? `<img id="img-preview" src="${currentAsset.url}" alt="preview" /><canvas id="inpaint-mask-canvas"></canvas>`
              : `<div style="padding:60px;color:var(--text-muted)">Click <b>✨ Generate Image</b> or <b>📤 Upload</b> to start</div>`}
          </div>
        </div>
        <div class="gallery-strip" id="img-gallery"></div>
      </div>
    `;

    const dl = document.getElementById("img-download");
    if (currentAsset) dl.href = currentAsset.url;

    // Gallery strip
    const gal = document.getElementById("img-gallery");
    images.forEach((im) => {
      const c = document.createElement("div");
      c.className = `thumb-card ${currentAsset?.id === im.id ? "active" : ""}`;
      c.innerHTML = `<img src="${im.url}" title="${app.escapeHtml(im.title)}" />`;
      c.onclick = () => { currentAsset = im; render({ sbTitle, sbActions, sbContent, stage }); };
      gal.appendChild(c);
    });

    // Interactive Mask Painting Canvas
    const maskCanvas = document.getElementById("inpaint-mask-canvas");
    const imgEl = document.getElementById("img-preview");
    if (maskCanvas && imgEl) {
      const syncSize = () => {
        maskCanvas.width = imgEl.naturalWidth || 512;
        maskCanvas.height = imgEl.naturalHeight || 512;
      };
      imgEl.onload = syncSize;
      if (imgEl.complete) syncSize();
      const ctx2d = maskCanvas.getContext("2d");

      const paintAt = (e) => {
        if (!maskMode || !isDrawing) return;
        const r = maskCanvas.getBoundingClientRect();
        const x = (e.clientX - r.left) * (maskCanvas.width / r.width);
        const y = (e.clientY - r.top) * (maskCanvas.height / r.height);
        ctx2d.fillStyle = "rgba(34, 211, 238, 0.72)";
        ctx2d.beginPath();
        ctx2d.arc(x, y, brushSize, 0, Math.PI * 2);
        ctx2d.fill();
      };
      maskCanvas.onmousedown = (e) => { isDrawing = true; paintAt(e); };
      maskCanvas.onmousemove = paintAt;
      window.addEventListener("mouseup", () => { isDrawing = false; });

      document.getElementById("btn-clear-mask").onclick = () => {
        ctx2d.clearRect(0, 0, maskCanvas.width, maskCanvas.height);
      };
    }

    document.getElementById("btn-toggle-mask").onclick = (e) => {
      maskMode = !maskMode;
      e.target.textContent = `🖌 Paint Mask: ${maskMode ? "ON" : "OFF"}`;
      e.target.style.borderColor = maskMode ? "var(--cyan)" : "";
    };

    document.getElementById("img-upload-inp").onchange = async (e) => {
      const file = e.target.files?.[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = async () => {
        const res = await app.api("/api/image/upload", {
          method: "POST",
          body: JSON.stringify({ data_url: reader.result, filename: file.name }),
        });
        currentAsset = res.asset;
        app.toast(`Uploaded ${file.name}`, "ok");
        render({ sbTitle, sbActions, sbContent, stage });
      };
      reader.readAsDataURL(file);
    };

    document.getElementById("img-upscale-btn").onclick = async () => {
      if (!currentAsset) return app.toast("Generate or upload an image first", "err");
      try {
        const res = await app.api("/api/image/upscale", { method: "POST", body: JSON.stringify({ asset_id: currentAsset.id, factor: 2.0 }) });
        currentAsset = res.asset;
        app.toast(`Upscaled to ${res.asset.meta.width}x${res.asset.meta.height}`, "ok");
        render({ sbTitle, sbActions, sbContent, stage });
      } catch (err) { app.handleError(err); }
    };

    document.getElementById("img-to-video").onclick = () => {
      if (currentAsset) window.StudioVideo.prefillKeyframeId = currentAsset.id;
      app.switchMode("video");
    };

    document.getElementById("img-batch-btn").onclick = async () => {
      const btn = document.getElementById("img-batch-btn");
      btn.disabled = true;
      try {
        const res = await app.api("/api/image/batch", {
          method: "POST",
          body: JSON.stringify({
            count: 2,
            prompt: document.getElementById("img-prompt").value,
            spec: document.getElementById("img-spec").value,
            mode: document.getElementById("img-mode").value,
            width: Number(document.getElementById("img-w").value),
            height: Number(document.getElementById("img-h").value),
            max_vram_gb: document.getElementById("img-vram").value ? Number(document.getElementById("img-vram").value) : null,
            max_ram_gb: document.getElementById("img-ram").value ? Number(document.getElementById("img-ram").value) : null,
            grade: document.getElementById("img-grade").value,
            seed: Number(document.getElementById("img-seed").value),
            procedural_only: document.getElementById("img-proc-only").checked,
          }),
        });
        currentAsset = res.asset;
        app.toast(`Generated ${res.count} batch variations`, "ok");
        render({ sbTitle, sbActions, sbContent, stage });
      } catch (err) { app.handleError(err); }
      finally { btn.disabled = false; }
    };

    document.getElementById("img-gen-btn").onclick = async () => {
      const btn = document.getElementById("img-gen-btn");
      btn.disabled = true;
      btn.textContent = "⏳ Generating...";
      try {
        const res = await app.api("/api/image/generate", {
          method: "POST",
          body: JSON.stringify({
            prompt: document.getElementById("img-prompt").value,
            spec: document.getElementById("img-spec").value,
            mode: document.getElementById("img-mode").value,
            width: Number(document.getElementById("img-w").value),
            height: Number(document.getElementById("img-h").value),
            max_vram_gb: document.getElementById("img-vram").value ? Number(document.getElementById("img-vram").value) : null,
            max_ram_gb: document.getElementById("img-ram").value ? Number(document.getElementById("img-ram").value) : null,
            grade: document.getElementById("img-grade").value,
            seed: Number(document.getElementById("img-seed").value),
            procedural_only: document.getElementById("img-proc-only").checked,
          }),
        });
        currentAsset = res.asset;
        app.toast(`Image generated (${res.asset.meta?.elapsed_s}s · ${res.asset.meta?.engine})`, "ok");
        render({ sbTitle, sbActions, sbContent, stage });
      } catch (err) {
        app.handleError(err);
      } finally {
        btn.disabled = false;
      }
    };

    document.getElementById("img-apply-edit").onclick = async () => {
      if (!currentAsset) return app.toast("Generate or upload an image first", "err");
      const btn = document.getElementById("img-apply-edit");
      btn.disabled = true;
      try {
        const maskDataUrl = maskCanvas && maskMode ? maskCanvas.toDataURL("image/png") : "";
        const res = await app.api("/api/image/edit", {
          method: "POST",
          body: JSON.stringify({
            asset_id: currentAsset.id,
            prompt: document.getElementById("img-edit-prompt").value,
            mask_data_url: maskDataUrl,
            filters: {
              brightness: Number(document.getElementById("flt-bright").value),
              contrast: Number(document.getElementById("flt-contrast").value),
              saturation: Number(document.getElementById("flt-sat").value),
              sharpness: Number(document.getElementById("flt-sharp").value),
            },
          }),
        });
        currentAsset = res.asset;
        app.toast("Image edit applied", "ok");
        render({ sbTitle, sbActions, sbContent, stage });
      } catch (err) {
        app.handleError(err);
      } finally {
        btn.disabled = false;
      }
    };
  }

  return { render, prefillPrompt: "" };
})();
