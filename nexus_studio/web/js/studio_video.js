/* Nexus Code — Video & Storyboard Timeline Studio */

window.StudioVideo = (() => {
  let currentAsset = null;
  let selectedKeyframes = [];

  async function render({ sbTitle, sbActions, sbContent, stage }) {
    const app = window.NexusApp;
    const sys = app.state.system || {};
    sbTitle.textContent = "VIDEO STUDIO";

    const all = await app.refreshAssets();
    const videos = all.filter((a) => a.kind === "video");
    const images = all.filter((a) => a.kind === "image");
    const audios = all.filter((a) => a.kind === "audio");
    if (!currentAsset && videos.length) currentAsset = videos[0];

    if (window.StudioVideo.prefillKeyframeId) {
      if (!selectedKeyframes.includes(window.StudioVideo.prefillKeyframeId)) {
        selectedKeyframes.push(window.StudioVideo.prefillKeyframeId);
      }
      window.StudioVideo.prefillKeyframeId = "";
    }

    sbContent.innerHTML = `
      <label class="field-label">Scene / Storyboard Prompt</label>
      <textarea id="vid-prompt" rows="3" placeholder="Describe cinematic scene or camera move...">Cinematic neon skyline flythrough at dusk</textarea>

      <div class="grid-2">
        <div>
          <label class="field-label">Camera Motion</label>
          <select id="vid-motion">${(sys.video_motions || ["zoom_in","zoom_out","pan_left","pan_right","dolly_tilt","orbit_pulse"]).map((m) => `<option value="${m}">${m}</option>`).join("")}</select>
        </div>
        <div>
          <label class="field-label">Export Format</label>
          <select id="vid-fmt"><option value="webp">Animated WebP</option><option value="gif">GIF</option><option value="mp4">MP4 (if ffmpeg)</option></select>
        </div>
      </div>

      <div class="grid-2">
        <div><label class="field-label">Duration (s)</label><input type="number" id="vid-dur" value="3" min="1" max="10" step="0.5" /></div>
        <div><label class="field-label">FPS</label><input type="number" id="vid-fps" value="12" min="6" max="24" /></div>
      </div>

      <div class="grid-2">
        <div><label class="field-label">Width</label><input type="number" id="vid-w" value="512" step="64" min="256" max="960" /></div>
        <div><label class="field-label">Height</label><input type="number" id="vid-h" value="384" step="64" min="256" max="960" /></div>
      </div>

      <label class="field-label">Subtitle / Caption Overlay</label>
      <input type="text" id="vid-caption" placeholder="Optional lower-third caption..." />

      <label class="field-label">Bind Audio / Voiceover Track</label>
      <select id="vid-audio">
        <option value="">None (silent)</option>
        ${audios.map((a) => `<option value="${a.id}">${app.escapeHtml(a.title)}</option>`).join("")}
      </select>

      <label class="field-label">Image Keyframes (${selectedKeyframes.length} selected)</label>
      <div id="vid-kf-picker" style="display:flex;gap:5px;flex-wrap:wrap;max-height:110px;overflow-y:auto;padding:4px;background:#141417;border:1px solid var(--border);border-radius:5px;">
        ${images.length ? "" : "<span style='font-size:11px;color:var(--text-muted)'>No images yet — will synthesize from prompt.</span>"}
      </div>

      <button class="btn-primary" id="vid-gen-btn" style="width:100%;margin-top:10px;">🎬 Render Video Sequence</button>
    `;

    const kfPicker = document.getElementById("vid-kf-picker");
    images.slice(0, 12).forEach((im) => {
      const sel = selectedKeyframes.includes(im.id);
      const wrap = document.createElement("div");
      wrap.style.cssText = `width:44px;height:44px;border-radius:4px;overflow:hidden;cursor:pointer;border:2px solid ${sel ? "var(--cyan)" : "transparent"}`;
      wrap.innerHTML = `<img src="${im.url}" style="width:100%;height:100%;object-fit:cover" title="${app.escapeHtml(im.title)}" />`;
      wrap.onclick = () => {
        if (selectedKeyframes.includes(im.id)) selectedKeyframes = selectedKeyframes.filter((x) => x !== im.id);
        else selectedKeyframes.push(im.id);
        render({ sbTitle, sbActions, sbContent, stage });
      };
      kfPicker.appendChild(wrap);
    });

    stage.innerHTML = `
      <div class="studio-stage">
        <div class="studio-toolbar">
          <div class="row">
            <strong>🎬 Video &amp; Timeline Stage</strong>
            <span class="pill-tag">${currentAsset ? `${currentAsset.meta?.motion} · ${currentAsset.meta?.frames} frames · ${currentAsset.meta?.fps} fps` : "Ready"}</span>
          </div>
          <div class="row">
            <button class="btn-secondary btn-sm" id="vid-clear-kf">Clear Keyframes</button>
            ${currentAsset ? `<a class="btn-secondary btn-sm" href="${currentAsset.url}" download style="text-decoration:none">⬇ Export Clip</a>` : ""}
          </div>
        </div>
        <div class="studio-canvas-area">
          ${currentAsset
            ? `<div class="canvas-stack">${
                currentAsset.url.endsWith(".mp4")
                  ? `<video src="${currentAsset.url}" controls autoplay loop style="max-height:66vh;max-width:100%"></video>`
                  : `<img src="${currentAsset.url}" alt="video clip" />`
              }</div>`
            : `<div style="color:var(--text-muted)">Select keyframes or enter a prompt and click <b>🎬 Render Video Sequence</b>.</div>`}
        </div>
        <div class="gallery-strip" id="vid-gallery"></div>
      </div>
    `;

    const gal = document.getElementById("vid-gallery");
    videos.forEach((v) => {
      const c = document.createElement("div");
      c.className = `thumb-card ${currentAsset?.id === v.id ? "active" : ""}`;
      c.innerHTML = v.url.endsWith(".mp4")
        ? `<span style="font-size:22px">🎬</span><span style="font-size:10px">${app.escapeHtml(v.meta?.motion || "mp4")}</span>`
        : `<img src="${v.url}" title="${app.escapeHtml(v.title)}" />`;
      c.onclick = () => { currentAsset = v; render({ sbTitle, sbActions, sbContent, stage }); };
      gal.appendChild(c);
    });

    document.getElementById("vid-clear-kf").onclick = () => {
      selectedKeyframes = [];
      render({ sbTitle, sbActions, sbContent, stage });
    };

    document.getElementById("vid-gen-btn").onclick = async () => {
      const btn = document.getElementById("vid-gen-btn");
      btn.disabled = true;
      btn.textContent = "⏳ Rendering frames...";
      try {
        const res = await app.api("/api/video/generate", {
          method: "POST",
          body: JSON.stringify({
            prompt: document.getElementById("vid-prompt").value,
            motion: document.getElementById("vid-motion").value,
            format: document.getElementById("vid-fmt").value,
            duration_s: Number(document.getElementById("vid-dur").value),
            fps: Number(document.getElementById("vid-fps").value),
            width: Number(document.getElementById("vid-w").value),
            height: Number(document.getElementById("vid-h").value),
            caption: document.getElementById("vid-caption").value,
            audio_asset_id: document.getElementById("vid-audio").value,
            keyframe_ids: selectedKeyframes,
            use_ai_keyframe: !document.getElementById("vid-draft-only")?.checked,
          }),
        });
        currentAsset = res.asset;
        app.toast(`Video rendered (${res.asset.meta?.frames} frames in ${res.asset.meta?.elapsed_s}s)`, "ok");
        render({ sbTitle, sbActions, sbContent, stage });
      } catch (err) {
        app.handleError(err);
      } finally {
        btn.disabled = false;
      }
    };
  }

  return { render, prefillKeyframeId: "" };
})();
