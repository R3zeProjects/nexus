/* Nexus Code — Audio, Music Synth, SFX, Offline TTS & WAV DSP Editor */

window.StudioAudio = (() => {
  let currentAsset = null;
  let subMode = "music"; // music | sfx | tts

  async function drawWaveform(url, canvas) {
    if (!url || !canvas) return;
    try {
      const resp = await fetch(url);
      const arr = await resp.arrayBuffer();
      const ac = new (window.AudioContext || window.webkitAudioContext)();
      const buf = await ac.decodeAudioData(arr);
      const data = buf.getChannelData(0);
      const ctx = canvas.getContext("2d");
      const w = canvas.width = canvas.clientWidth * 2;
      const h = canvas.height = 240;
      ctx.fillStyle = "#111115";
      ctx.fillRect(0, 0, w, h);
      const step = Math.max(1, Math.floor(data.length / w));
      ctx.strokeStyle = "#22d3ee";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      for (let x = 0; x < w; x++) {
        let min = 1, max = -1;
        for (let j = 0; j < step; j++) {
          const v = data[x * step + j] || 0;
          if (v < min) min = v;
          if (v > max) max = v;
        }
        ctx.moveTo(x, (1 - max) * h * 0.5);
        ctx.lineTo(x, (1 - min) * h * 0.5);
      }
      ctx.stroke();
      ac.close();
    } catch {}
  }

  async function render({ sbTitle, sbActions, sbContent, stage }) {
    const app = window.NexusApp;
    const sys = app.state.system || {};
    sbTitle.textContent = "AUDIO & MUSIC STUDIO";

    const tracks = (await app.refreshAssets()).filter((a) => a.kind === "audio");
    if (!currentAsset && tracks.length) currentAsset = tracks[0];

    sbContent.innerHTML = `
      <div class="row" style="margin-bottom:8px">
        <button class="btn-secondary btn-sm" id="atab-music" style="flex:1;${subMode==="music"?"border-color:var(--accent)":""}">🎹 Music</button>
        <button class="btn-secondary btn-sm" id="atab-sfx" style="flex:1;${subMode==="sfx"?"border-color:var(--accent)":""}">💥 SFX</button>
        <button class="btn-secondary btn-sm" id="atab-tts" style="flex:1;${subMode==="tts"?"border-color:var(--accent)":""}">🗣 Voice</button>
      </div>
      <div id="audio-controls"></div>
      <div style="margin-top:14px;border-top:1px solid var(--border);padding-top:10px;">
        <div class="field-label" style="margin-top:0">🎛 WAV DSP EDITOR</div>
        <div class="grid-2">
          <div><label class="field-label">Speed / Pitch</label><input type="number" id="aud-speed" value="1.0" step="0.1" min="0.5" max="2.0" /></div>
          <div><label class="field-label">Gain (dB)</label><input type="number" id="aud-gain" value="0" step="1" min="-18" max="18" /></div>
        </div>
        <div class="grid-2">
          <div><label class="field-label">Trim Start (s)</label><input type="number" id="aud-start" value="0" step="0.5" min="0" /></div>
          <div><label class="field-label">Fade (s)</label><input type="number" id="aud-fade" value="0.3" step="0.1" min="0" max="3" /></div>
        </div>
        <div class="row" style="margin-top:6px;font-size:11px">
          <label class="row" style="cursor:pointer"><input type="checkbox" id="aud-rev" style="width:auto" /> Reverse</label>
          <label class="row" style="cursor:pointer"><input type="checkbox" id="aud-lp" style="width:auto" /> Warm Lowpass</label>
        </div>
        <button class="btn-secondary" id="aud-apply-fx" style="width:100%;margin-top:8px;">Apply Audio FX</button>
      </div>
      <div style="margin-top:14px;border-top:1px solid var(--border);padding-top:10px;">
        <div class="field-label" style="margin-top:0">🎚 MIXER &amp; SEAMLESS STITCHER</div>
        <select id="mix-b">
          ${tracks.map((t) => `<option value="${t.id}">${app.escapeHtml(t.title)}</option>`).join("") || "<option value=''>Generate 2+ tracks</option>"}
        </select>
        <div class="grid-2" style="margin-top:4px">
          <div><label class="field-label">Track B (dB)</label><input type="number" id="mix-gb" value="-6" min="-30" max="6" /></div>
          <div><label class="field-label">Transition (s)</label><input type="number" id="mix-xf" value="0.35" step="0.05" min="0" max="3" /></div>
        </div>
        <div class="grid-2" style="margin-top:6px">
          <button class="btn-secondary" id="aud-mix-btn">🎚 Parallel Mix</button>
          <button class="btn-secondary" id="aud-stitch-btn">🔗 Smooth Stitch</button>
        </div>
      </div>
      <div style="margin-top:14px;border-top:1px solid var(--border);padding-top:10px;">
        <div class="field-label" style="margin-top:0">🔬 PHYSICS MODAL SYNTH (R&amp;D v2)</div>
        <div class="grid-2">
          <div><label class="field-label">Modes (4..32)</label><input type="number" id="mod-modes" value="16" min="4" max="32" /></div>
          <div><label class="field-label">Duration (s)</label><input type="number" id="mod-dur" value="3.0" step="0.5" min="0.5" max="15" /></div>
        </div>
        <button class="btn-secondary" id="aud-modal-btn" style="width:100%;margin-top:6px;">🔬 Synthesize Modal String+Drum</button>
      </div>
    `;

    document.getElementById("atab-music").onclick = () => { subMode = "music"; render({ sbTitle, sbActions, sbContent, stage }); };
    document.getElementById("atab-sfx").onclick = () => { subMode = "sfx"; render({ sbTitle, sbActions, sbContent, stage }); };
    document.getElementById("atab-tts").onclick = () => { subMode = "tts"; render({ sbTitle, sbActions, sbContent, stage }); };

    const ctrl = document.getElementById("audio-controls");
    if (subMode === "music") {
      ctrl.innerHTML = `
        <label class="field-label">Music Engine Mode</label>
        <select id="aud-gen-mode">
          <option value="neural_music" selected>Neural Music (MusicGen / ACE-Step · Model Required)</option>
          <option value="procedural_synth">Procedural Studio Synth (Instant · No Model)</option>
          <option value="modal_physics">Modal Physics String+Drum (R&amp;D v2)</option>
        </select>
        <label class="field-label">Nexus Compression Spec</label>
        <select id="aud-spec">
          <option value="ultra:hq" selected>ultra:hq (3-bit + FP16 Outliers · Low VRAM)</option>
          <option value="fp8">fp8 (8-bit Ada FP8 · Max Fidelity)</option>
          <option value="nano">nano (&lt;=4 GB Stream + FP16 Outliers)</option>
          <option value="eco:hq">eco:hq (4-bit NF4 + FP16 Outliers)</option>
        </select>
        <label class="field-label">Track Description</label>
        <input type="text" id="aud-prompt" value="Midnight cyberpunk synthwave groove" />
        <div class="grid-2">
          <div><label class="field-label">Mood</label><select id="aud-mood">${(sys.audio_moods || ["cyberpunk","lofi","cinematic","ambient","synthwave"]).map((m)=>`<option value="${m}">${m}</option>`).join("")}</select></div>
          <div><label class="field-label">Key</label><select id="aud-key"><option>Am</option><option>Cm</option><option>Dm</option><option>Em</option><option>Fmaj</option><option>Gmaj</option></select></div>
        </div>
        <div class="grid-2">
          <div><label class="field-label">BPM</label><input type="number" id="aud-bpm" value="112" min="60" max="170" /></div>
          <div><label class="field-label">Duration (s)</label><input type="number" id="aud-dur" value="8" min="2" max="30" /></div>
        </div>
        <button class="btn-primary" id="aud-gen-btn" style="width:100%;margin-top:10px;">🎹 Generate Music (WAV)</button>
      `;
    } else if (subMode === "sfx") {
      ctrl.innerHTML = `
        <label class="field-label">SFX Preset</label>
        <select id="aud-sfx-type">${(sys.audio_sfx || ["laser","explosion","rain","sci_fi_hum","chime","ui_click","powerup","wind"]).map((s)=>`<option value="${s}">${s}</option>`).join("")}</select>
        <label class="field-label">Duration (s)</label>
        <input type="number" id="aud-sfx-dur" value="1.5" step="0.25" min="0.25" max="10" />
        <button class="btn-primary" id="aud-gen-btn" style="width:100%;margin-top:10px;">💥 Generate SFX (WAV)</button>
      `;
    } else {
      ctrl.innerHTML = `
        <label class="field-label">Spoken Text (Offline SAPI TTS)</label>
        <textarea id="aud-tts-text" rows="3">Welcome to Nexus Code, your universal AI studio.</textarea>
        <label class="field-label">Speech Rate (-5..+5)</label>
        <input type="number" id="aud-tts-rate" value="0" min="-5" max="5" />
        <button class="btn-primary" id="aud-gen-btn" style="width:100%;margin-top:10px;">🗣 Synthesize Voice (WAV)</button>
      `;
    }

    stage.innerHTML = `
      <div class="studio-stage">
        <div class="studio-toolbar">
          <div class="row">
            <strong>🎵 Audio Deck &amp; Waveform</strong>
            <span class="pill-tag">${currentAsset ? app.escapeHtml(currentAsset.title) : "Ready"}</span>
          </div>
          ${currentAsset ? `<a class="btn-secondary btn-sm" href="${currentAsset.url}" download style="text-decoration:none">⬇ Download WAV</a>` : ""}
        </div>
        <div class="studio-canvas-area">
          <div class="audio-stage-box">
            <canvas id="audio-wave-canvas"></canvas>
            ${currentAsset
              ? `<audio id="audio-player" controls src="${currentAsset.url}" style="width:100%"></audio>
                 <div class="asset-meta">Prompt: ${app.escapeHtml(currentAsset.prompt || currentAsset.title)} · ${currentAsset.meta?.duration_s || ""}s</div>`
              : `<div style="color:var(--text-muted);text-align:center;padding:24px;">Generate Music, SFX, or Voice on the left to inspect waveform &amp; apply FX.</div>`}
          </div>
        </div>
        <div class="gallery-strip" id="aud-gallery"></div>
      </div>
    `;

    if (currentAsset) {
      drawWaveform(currentAsset.url, document.getElementById("audio-wave-canvas"));
    }

    const gal = document.getElementById("aud-gallery");
    tracks.forEach((tr) => {
      const c = document.createElement("div");
      c.className = `thumb-card ${currentAsset?.id === tr.id ? "active" : ""}`;
      c.style.padding = "6px";
      c.innerHTML = `<span style="font-size:20px">🎵</span><span style="font-size:10px;text-align:center;overflow:hidden;max-width:76px;text-overflow:ellipsis;white-space:nowrap">${app.escapeHtml(tr.title)}</span>`;
      c.onclick = () => { currentAsset = tr; render({ sbTitle, sbActions, sbContent, stage }); };
      gal.appendChild(c);
    });

    document.getElementById("aud-gen-btn").onclick = async () => {
      const btn = document.getElementById("aud-gen-btn");
      btn.disabled = true;
      try {
        let res;
        if (subMode === "music") {
          res = await app.api("/api/audio/music", {
            method: "POST",
            body: JSON.stringify({
              generation_mode: document.getElementById("aud-gen-mode").value,
              spec: document.getElementById("aud-spec").value,
              prompt: document.getElementById("aud-prompt").value,
              mood: document.getElementById("aud-mood").value,
              key: document.getElementById("aud-key").value,
              bpm: Number(document.getElementById("aud-bpm").value),
              duration_s: Number(document.getElementById("aud-dur").value),
            }),
          });
        } else if (subMode === "sfx") {
          res = await app.api("/api/audio/sfx", {
            method: "POST",
            body: JSON.stringify({
              sfx_type: document.getElementById("aud-sfx-type").value,
              duration_s: Number(document.getElementById("aud-sfx-dur").value),
            }),
          });
        } else {
          res = await app.api("/api/audio/tts", {
            method: "POST",
            body: JSON.stringify({
              text: document.getElementById("aud-tts-text").value,
              rate: Number(document.getElementById("aud-tts-rate").value),
            }),
          });
        }
        currentAsset = res.asset;
        app.toast(`Audio generated: ${res.asset.title}`, "ok");
        render({ sbTitle, sbActions, sbContent, stage });
      } catch (err) {
        app.handleError ? app.handleError(err) : app.toast(err.message, "err");
      } finally {
        btn.disabled = false;
      }
    };

    document.getElementById("aud-modal-btn").onclick = async () => {
      try {
        const res = await app.api("/api/audio/modal", {
          method: "POST",
          body: JSON.stringify({
            modes: Number(document.getElementById("mod-modes").value),
            duration_s: Number(document.getElementById("mod-dur").value),
          }),
        });
        currentAsset = res.asset;
        app.toast(`Modal physics audio ready (${res.asset.meta.fundamental_hz} Hz · ${res.asset.meta.modes} modes)`, "ok");
        render({ sbTitle, sbActions, sbContent, stage });
      } catch (err) { app.handleError(err); }
    };

    document.getElementById("aud-mix-btn").onclick = async () => {
      const idB = document.getElementById("mix-b").value;
      if (!currentAsset || !idB) return app.toast("Select two tracks to mix", "err");
      try {
        const res = await app.api("/api/audio/mix", {
          method: "POST",
          body: JSON.stringify({
            asset_a_id: currentAsset.id,
            asset_b_id: idB,
            gain_b_db: Number(document.getElementById("mix-gb").value),
            loop_crossfade_s: Number(document.getElementById("mix-xf").value),
          }),
        });
        currentAsset = res.asset;
        app.toast(`Mixed track ready (${res.asset.meta.duration_s}s)`, "ok");
        render({ sbTitle, sbActions, sbContent, stage });
      } catch (err) { app.handleError(err); }
    };

    document.getElementById("aud-stitch-btn").onclick = async () => {
      const idB = document.getElementById("mix-b").value;
      if (!currentAsset || !idB) return app.toast("Select two tracks to stitch", "err");
      try {
        const res = await app.api("/api/audio/stitch", {
          method: "POST",
          body: JSON.stringify({
            asset_a_id: currentAsset.id,
            asset_b_id: idB,
            crossfade_s: Number(document.getElementById("mix-xf").value),
          }),
        });
        currentAsset = res.asset;
        app.toast(`Seamlessly stitched (${res.asset.meta.duration_s}s · equal-power cosine)`, "ok");
        render({ sbTitle, sbActions, sbContent, stage });
      } catch (err) { app.handleError(err); }
    };

    document.getElementById("aud-apply-fx").onclick = async () => {
      if (!currentAsset) return app.toast("Generate an audio track first", "err");
      try {
        const res = await app.api("/api/audio/process", {
          method: "POST",
          body: JSON.stringify({
            asset_id: currentAsset.id,
            speed: Number(document.getElementById("aud-speed").value),
            gain_db: Number(document.getElementById("aud-gain").value),
            start_s: Number(document.getElementById("aud-start").value),
            fade_s: Number(document.getElementById("aud-fade").value),
            reverse: document.getElementById("aud-rev").checked,
            lowpass: document.getElementById("aud-lp").checked,
          }),
        });
        currentAsset = res.asset;
        app.toast("Audio DSP FX applied", "ok");
        render({ sbTitle, sbActions, sbContent, stage });
      } catch (err) {
        app.toast(err.message, "err");
      }
    };
  }

  return { render };
})();
