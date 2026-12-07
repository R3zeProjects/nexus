/* Nexus Code — Voice Studio (Neural Voiceover with Pauses/SRT, Voice Changer DSP & Mic Recorder, Whisper STT) */

window.StudioVoice = (() => {
  let subTab = "voiceover"; // voiceover | changer | stt
  let currentAsset = null;
  let lastSubs = [];
  let selectedPreset = "robot";
  let isRecording = false;
  let recCtx = null, recStream = null, recBuffers = [];

  function encodeWavPCM(samples, sampleRate) {
    const buf = new ArrayBuffer(44 + samples.length * 2);
    const v = new DataView(buf);
    const writeStr = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
    writeStr(0, "RIFF");
    v.setUint32(4, 36 + samples.length * 2, true);
    writeStr(8, "WAVE");
    writeStr(12, "fmt ");
    v.setUint32(16, 16, true);
    v.setUint16(20, 1, true);
    v.setUint16(22, 1, true);
    v.setUint32(24, sampleRate, true);
    v.setUint32(28, sampleRate * 2, true);
    v.setUint16(32, 2, true);
    v.setUint16(34, 16, true);
    writeStr(36, "data");
    v.setUint32(40, samples.length * 2, true);
    for (let i = 0; i < samples.length; i++) {
      const s = Math.max(-1, Math.min(1, samples[i]));
      v.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    }
    return new Blob([buf], { type: "audio/wav" });
  }

  async function render({ sbTitle, sbActions, sbContent, stage }) {
    const app = window.NexusApp;
    sbTitle.textContent = "VOICE STUDIO";

    const [voicesRes, presetsRes, assets] = await Promise.all([
      app.api("/api/voice/voices"),
      app.api("/api/voice/presets"),
      app.refreshAssets(),
    ]);
    const voices = voicesRes.voices || [];
    const presets = presetsRes.presets || {};
    const audioAssets = assets.filter((a) => a.kind === "audio");
    if (!currentAsset && audioAssets.length) currentAsset = audioAssets[0];

    const tools = app.state.system?.models_summary?.tools || {};
    const ttsReady = tools["voice.neural_tts"]?.ready;
    const sttReady = tools["voice.stt"]?.ready;

    sbContent.innerHTML = `
      <div class="row" style="margin-bottom:10px">
        <button class="btn-secondary btn-sm" id="vtab-vo" style="flex:1;${subTab==="voiceover"?"border-color:var(--accent)":""}">🗣 Voiceover</button>
        <button class="btn-secondary btn-sm" id="vtab-vc" style="flex:1;${subTab==="changer"?"border-color:var(--accent)":""}">🎭 Changer</button>
        <button class="btn-secondary btn-sm" id="vtab-stt" style="flex:1;${subTab==="stt"?"border-color:var(--accent)":""}">📝 STT</button>
      </div>
      <div id="voice-sb-body"></div>
    `;

    document.getElementById("vtab-vo").onclick = () => { subTab = "voiceover"; render({ sbTitle, sbActions, sbContent, stage }); };
    document.getElementById("vtab-vc").onclick = () => { subTab = "changer"; render({ sbTitle, sbActions, sbContent, stage }); };
    document.getElementById("vtab-stt").onclick = () => { subTab = "stt"; render({ sbTitle, sbActions, sbContent, stage }); };

    const sb = document.getElementById("voice-sb-body");

    if (subTab === "voiceover") {
      sb.innerHTML = `
        ${!ttsReady ? `<div class="asset-card" style="border-color:var(--amber);margin-bottom:8px;font-size:11px">
          <b>⚠ Neural TTS model not installed.</b>
          <div style="margin-top:4px">Download <b>MMS-TTS</b> or <b>Piper</b> in <b>📦 Models</b> for neural speech, or select system voice below.</div>
          <button class="btn-secondary btn-sm" id="vo-open-models" style="margin-top:6px">📦 Open Models</button>
        </div>` : ""}

        <label class="field-label">Voice Model (Neural Required)</label>
        <select id="vo-voice">
          ${voices.map((v) => `<option value="${app.escapeHtml(v.id)}">${v.neural ? "🧠 " : "🖥 "}${app.escapeHtml(v.name)}</option>`).join("")}
        </select>
        <label class="field-label">Bark Speaker Preset (for Suno Bark)</label>
        <select id="vo-preset">
          <option value="">Default</option>
          <option value="v2/ru_speaker_6">RU Expressive Male (v2/ru_speaker_6)</option>
          <option value="v2/ru_speaker_5">RU Expressive Female (v2/ru_speaker_5)</option>
          <option value="v2/en_speaker_6">EN Narrator (v2/en_speaker_6)</option>
          <option value="v2/en_speaker_9">EN Expressive Female (v2/en_speaker_9)</option>
        </select>
        <label class="row" style="margin-top:6px;font-size:11px;cursor:pointer;color:var(--amber)">
          <input type="checkbox" id="vo-allow-sapi" style="width:auto" /> Allow Mechanical OS Draft (not neural)
        </label>

        <div class="grid-2">
          <div><label class="field-label">Speed</label><input type="number" id="vo-speed" value="1.0" step="0.05" min="0.5" max="2.0" /></div>
          <div><label class="field-label">Pitch (st)</label><input type="number" id="vo-pitch" value="0" step="0.5" min="-12" max="12" /></div>
        </div>

        <label class="row" style="margin-top:8px;font-size:11px;cursor:pointer">
          <input type="checkbox" id="vo-autopauses" checked style="width:auto" /> Auto punctuation pauses
        </label>
        <div class="grid-2">
          <div><label class="field-label">Comma (ms)</label><input type="number" id="vo-comma" value="180" step="20" min="0" max="1500" /></div>
          <div><label class="field-label">Sentence (ms)</label><input type="number" id="vo-sent" value="420" step="40" min="0" max="2500" /></div>
        </div>
        <label class="field-label">Paragraph pause (ms)</label>
        <input type="number" id="vo-para" value="900" step="50" min="0" max="4000" />

        <label class="field-label">Background Music Bed (Sidechain Ducking)</label>
        <select id="vo-bg">
          <option value="">None</option>
          ${audioAssets.map((a) => `<option value="${a.id}">${app.escapeHtml(a.title)}</option>`).join("")}
        </select>
        <div class="grid-2">
          <div><label class="field-label">Music Gain (dB)</label><input type="number" id="vo-bggain" value="-14" min="-36" max="0" /></div>
          <div><label class="field-label">Ducking (dB)</label><input type="number" id="vo-duck" value="-12" min="-30" max="0" /></div>
        </div>

        <button class="btn-primary" id="vo-render-btn" style="width:100%;margin-top:10px;">🗣 Render Voiceover + SRT</button>
      `;

      const openMod = document.getElementById("vo-open-models");
      if (openMod) openMod.onclick = () => app.switchMode("models");

      stage.innerHTML = `
        <div class="studio-stage">
          <div class="studio-toolbar">
            <div class="row">
              <strong>🗣 Neural Voiceover Script Editor</strong>
              <span class="pill-tag" id="vo-seg-info">Supports [pause], [breath], [speed], [pitch], [volume], Speaker:</span>
            </div>
            <div class="row">
              ${currentAsset ? `<a class="btn-secondary btn-sm" href="${currentAsset.url}" download style="text-decoration:none">⬇ WAV</a>` : ""}
              ${currentAsset?.meta?.srt_url ? `<a class="btn-secondary btn-sm" href="${currentAsset.meta.srt_url}" download style="text-decoration:none">⬇ SRT</a>` : ""}
            </div>
          </div>
          <div style="padding:14px 18px;display:flex;flex-direction:column;gap:10px;flex:1;overflow-y:auto;">
            <div class="row" style="flex-wrap:wrap">
              <button class="mini-btn" data-ins="[pause 400ms] ">+ Pause 0.4s</button>
              <button class="mini-btn" data-ins="[pause 1.2s] ">+ Pause 1.2s</button>
              <button class="mini-btn" data-ins="[breath] ">+ Breath</button>
              <button class="mini-btn" data-ins="[speed 1.15] ">+ Speed 1.15×</button>
              <button class="mini-btn" data-ins="[pitch +2] ">+ Pitch +2</button>
              <button class="mini-btn" data-ins="[volume -3] ">+ Volume -3dB</button>
              <button class="mini-btn" data-ins="\nHero: ">+ Speaker</button>
              <button class="btn-secondary btn-sm" id="vo-preview-btn">🔍 Preview Timing</button>
            </div>
            <textarea id="vo-script" rows="7" style="font-family:var(--font-mono);font-size:13px;line-height:1.5">Narrator: Welcome to Nexus Code. [pause 600ms]
[breath] This is the neural voiceover studio with pauses, breathing, multi-speaker cues, and timed subtitles. [pause 900ms]

[speed 1.1] Ready to run on local or cloud models!</textarea>
            ${currentAsset ? `<div class="asset-card">
              <div class="row-between"><strong>${app.escapeHtml(currentAsset.title)}</strong><span class="asset-meta">${currentAsset.meta?.duration_s || ""}s · ${(currentAsset.meta?.voices || []).join(", ")}</span></div>
              <audio controls src="${currentAsset.url}" style="width:100%"></audio>
            </div>` : ""}
            <div id="vo-subs-box" class="asset-card" style="font-family:var(--font-mono);font-size:11px;max-height:180px;overflow-y:auto;">
              ${lastSubs.length ? lastSubs.map((s) => `<div><span style="color:var(--cyan)">[${s.start.toFixed(2)}s → ${s.end.toFixed(2)}s]</span> ${app.escapeHtml(s.text)}</div>`).join("") : "<span style='color:var(--text-muted)'>Timed subtitles (SRT) will appear here after rendering.</span>"}
            </div>
          </div>
          <div class="gallery-strip" id="voice-gallery"></div>
        </div>
      `;

      const ta = document.getElementById("vo-script");
      stage.querySelectorAll("[data-ins]").forEach((btn) => {
        btn.onclick = () => {
          const s = ta.selectionStart;
          const ins = btn.dataset.ins;
          ta.value = ta.value.slice(0, s) + ins + ta.value.slice(ta.selectionEnd);
          ta.focus();
          ta.selectionStart = ta.selectionEnd = s + ins.length;
        };
      });

      document.getElementById("vo-preview-btn").onclick = async () => {
        const res = await app.api("/api/voice/preview_script", {
          method: "POST",
          body: JSON.stringify({
            script: ta.value,
            auto_pauses: document.getElementById("vo-autopauses").checked,
            comma_ms: Number(document.getElementById("vo-comma").value),
            sentence_ms: Number(document.getElementById("vo-sent").value),
            paragraph_ms: Number(document.getElementById("vo-para").value),
          }),
        });
        document.getElementById("vo-seg-info").textContent =
          `${res.speech_segments} speech · ${res.pause_ms_total} ms pauses · speakers: ${(res.speakers || []).join(", ")}`;
      };

      document.getElementById("vo-render-btn").onclick = async () => {
        const btn = document.getElementById("vo-render-btn");
        btn.disabled = true;
        btn.textContent = "⏳ Synthesizing...";
        try {
          const res = await app.api("/api/voice/voiceover", {
            method: "POST",
            body: JSON.stringify({
              script: ta.value,
              voice_id: document.getElementById("vo-voice").value,
              voice_preset: document.getElementById("vo-preset").value,
              allow_system_fallback: document.getElementById("vo-allow-sapi").checked,
              speed: Number(document.getElementById("vo-speed").value),
              pitch: Number(document.getElementById("vo-pitch").value),
              auto_pauses: document.getElementById("vo-autopauses").checked,
              comma_ms: Number(document.getElementById("vo-comma").value),
              sentence_ms: Number(document.getElementById("vo-sent").value),
              paragraph_ms: Number(document.getElementById("vo-para").value),
              bg_asset_id: document.getElementById("vo-bg").value,
              bg_gain_db: Number(document.getElementById("vo-bggain").value),
              duck_db: Number(document.getElementById("vo-duck").value),
            }),
          });
          currentAsset = res.asset;
          lastSubs = res.subtitles || [];
          app.toast(`Voiceover rendered (${res.asset.meta?.duration_s}s)`, "ok");
          render({ sbTitle, sbActions, sbContent, stage });
        } catch (err) {
          app.handleError(err);
        } finally {
          btn.disabled = false;
        }
      };
    } else if (subTab === "changer") {
      sb.innerHTML = `
        <label class="field-label">Source Voice Clip</label>
        <select id="vc-source">
          ${audioAssets.map((a) => `<option value="${a.id}" ${currentAsset?.id === a.id ? "selected" : ""}>${app.escapeHtml(a.title)}</option>`).join("") || "<option value=''>Record or upload WAV first</option>"}
        </select>

        <div class="row" style="margin-top:8px">
          <button class="btn-secondary btn-sm" id="vc-rec-btn" style="flex:1">${isRecording ? "⏹ Stop Mic" : "🎙 Record Mic"}</button>
          <label class="btn-secondary btn-sm" style="cursor:pointer">📤 WAV<input type="file" id="vc-upload" accept="audio/wav" class="hidden" /></label>
        </div>

        <label class="field-label">Voice Preset (14 DSP Chains)</label>
        <div style="display:grid;grid-template-columns:1fr 1fr;gap:4px;max-height:190px;overflow-y:auto;">
          ${Object.entries(presets).map(([k, p]) => `<button class="btn-secondary btn-sm vc-preset" data-p="${k}" style="text-align:left;${selectedPreset===k?"border-color:var(--cyan)":""}">${app.escapeHtml(p.label)}</button>`).join("")}
        </div>

        <div class="grid-2" style="margin-top:6px">
          <div><label class="field-label">Pitch (st)</label><input type="number" id="vc-pitch" placeholder="preset" step="0.5" min="-12" max="12" /></div>
          <div><label class="field-label">Formant</label><input type="number" id="vc-formant" placeholder="preset" step="0.05" min="0.5" max="1.8" /></div>
        </div>
        <div class="grid-2">
          <div><label class="field-label">Reverb (0..1)</label><input type="number" id="vc-reverb" placeholder="preset" step="0.05" min="0" max="1" /></div>
          <div><label class="field-label">Dry/Wet</label><input type="number" id="vc-mix" value="1.0" step="0.1" min="0" max="1" /></div>
        </div>

        <button class="btn-primary" id="vc-apply-btn" style="width:100%;margin-top:10px;">🎭 Transform Voice</button>
      `;

      stage.innerHTML = `
        <div class="studio-stage">
          <div class="studio-toolbar">
            <strong>🎭 Real-Time DSP Voice Changer (Pitch · Formant · Vocoder · Reverb)</strong>
            ${currentAsset ? `<a class="btn-secondary btn-sm" href="${currentAsset.url}" download style="text-decoration:none">⬇ Download WAV</a>` : ""}
          </div>
          <div class="studio-canvas-area">
            <div class="audio-stage-box">
              ${currentAsset ? `<div><strong>${app.escapeHtml(currentAsset.title)}</strong></div>
              <audio controls src="${currentAsset.url}" style="width:100%"></audio>
              <div class="asset-meta">Preset: ${app.escapeHtml(currentAsset.meta?.preset || currentAsset.meta?.subtype || "")} · ${currentAsset.meta?.duration_s || ""}s</div>`
              : `<div style="text-align:center;color:var(--text-muted);padding:24px">Click <b>🎙 Record Mic</b>, upload a WAV, or pick a Voiceover clip on the left to transform it.</div>`}
            </div>
          </div>
          <div class="gallery-strip" id="voice-gallery"></div>
        </div>
      `;

      sb.querySelectorAll(".vc-preset").forEach((b) => {
        b.onclick = () => { selectedPreset = b.dataset.p; render({ sbTitle, sbActions, sbContent, stage }); };
      });

      document.getElementById("vc-upload").onchange = (e) => {
        const file = e.target.files?.[0];
        if (!file) return;
        const r = new FileReader();
        r.onload = async () => {
          const res = await app.api("/api/voice/upload", { method: "POST", body: JSON.stringify({ data_url: r.result, filename: file.name }) });
          currentAsset = res.asset;
          app.toast(`Uploaded ${file.name}`, "ok");
          render({ sbTitle, sbActions, sbContent, stage });
        };
        r.readAsDataURL(file);
      };

      document.getElementById("vc-rec-btn").onclick = async () => {
        if (!isRecording) {
          try {
            recStream = await navigator.mediaDevices.getUserMedia({ audio: true });
            recCtx = new (window.AudioContext || window.webkitAudioContext)();
            const src = recCtx.createMediaStreamSource(recStream);
            const proc = recCtx.createScriptProcessor(4096, 1, 1);
            recBuffers = [];
            proc.onaudioprocess = (ev) => recBuffers.push(new Float32Array(ev.inputBuffer.getChannelData(0)));
            src.connect(proc);
            proc.connect(recCtx.destination);
            isRecording = true;
            app.toast("Recording microphone... click Stop Mic when done", "info");
            render({ sbTitle, sbActions, sbContent, stage });
          } catch (err) {
            app.toast(`Mic error: ${err.message}`, "err");
          }
        } else {
          isRecording = false;
          const sr = recCtx.sampleRate;
          recStream.getTracks().forEach((t) => t.stop());
          recCtx.close();
          const len = recBuffers.reduce((a, b) => a + b.length, 0);
          const merged = new Float32Array(len);
          let off = 0;
          recBuffers.forEach((b) => { merged.set(b, off); off += b.length; });
          const blob = encodeWavPCM(merged, sr);
          const r = new FileReader();
          r.onload = async () => {
            const res = await app.api("/api/voice/upload", { method: "POST", body: JSON.stringify({ data_url: r.result, filename: "mic_recording.wav" }) });
            currentAsset = res.asset;
            app.toast("Microphone clip saved", "ok");
            render({ sbTitle, sbActions, sbContent, stage });
          };
          r.readAsDataURL(blob);
        }
      };

      document.getElementById("vc-apply-btn").onclick = async () => {
        const aid = document.getElementById("vc-source").value;
        if (!aid) return app.toast("Select or record a voice clip first", "err");
        const payload = {
          asset_id: aid,
          preset: selectedPreset,
          dry_wet: Number(document.getElementById("vc-mix").value),
        };
        const p = document.getElementById("vc-pitch").value;
        const f = document.getElementById("vc-formant").value;
        const rv = document.getElementById("vc-reverb").value;
        if (p !== "") payload.pitch = Number(p);
        if (f !== "") payload.formant = Number(f);
        if (rv !== "") payload.reverb = Number(rv);
        try {
          const res = await app.api("/api/voice/change", { method: "POST", body: JSON.stringify(payload) });
          currentAsset = res.asset;
          app.toast(`Transformed: ${res.asset.title}`, "ok");
          render({ sbTitle, sbActions, sbContent, stage });
        } catch (err) {
          app.handleError(err);
        }
      };
    } else {
      // Speech-to-Text (Whisper)
      sb.innerHTML = `
        ${!sttReady ? `<div class="asset-card" style="border-color:var(--amber);margin-bottom:8px;font-size:11px">
          <b>⚠ Local Whisper model required.</b>
          <div style="margin-top:4px">Download <b>Whisper small</b> or <b>tiny</b> (MIT) in <b>📦 Models</b>.</div>
          <button class="btn-secondary btn-sm" id="stt-open-models" style="margin-top:6px">📦 Open Models</button>
        </div>` : ""}
        <label class="field-label">Audio Asset to Transcribe</label>
        <select id="stt-source">
          ${audioAssets.map((a) => `<option value="${a.id}" ${currentAsset?.id === a.id ? "selected" : ""}>${app.escapeHtml(a.title)}</option>`).join("")}
        </select>
        <label class="field-label">Language</label>
        <select id="stt-lang"><option value="auto">Auto-detect</option><option value="ru">Russian</option><option value="en">English</option></select>
        <button class="btn-primary" id="stt-run-btn" style="width:100%;margin-top:10px;">📝 Transcribe + Generate SRT</button>
      `;
      const om = document.getElementById("stt-open-models");
      if (om) om.onclick = () => app.switchMode("models");

      stage.innerHTML = `
        <div class="studio-stage">
          <div class="studio-toolbar"><strong>📝 Local Whisper Speech-to-Text &amp; Subtitles</strong></div>
          <div style="padding:18px;flex:1;overflow-y:auto">
            <textarea id="stt-output" rows="10" placeholder="Transcript & SRT subtitles will appear here..."></textarea>
          </div>
          <div class="gallery-strip" id="voice-gallery"></div>
        </div>
      `;
      document.getElementById("stt-run-btn").onclick = async () => {
        const aid = document.getElementById("stt-source").value;
        if (!aid) return app.toast("No audio clip selected", "err");
        try {
          const res = await app.api("/api/voice/transcribe", {
            method: "POST",
            body: JSON.stringify({ asset_id: aid, language: document.getElementById("stt-lang").value }),
          });
          document.getElementById("stt-output").value = `${res.text}\n\n--- SRT ---\n${res.srt}`;
          app.toast(`Transcribed via ${res.model} (${res.elapsed_s}s)`, "ok");
        } catch (err) {
          app.handleError(err);
        }
      };
    }

    const gal = document.getElementById("voice-gallery");
    if (gal) {
      audioAssets.forEach((tr) => {
        const c = document.createElement("div");
        c.className = `thumb-card ${currentAsset?.id === tr.id ? "active" : ""}`;
        c.style.padding = "6px";
        c.innerHTML = `<span style="font-size:18px">🎙</span><span style="font-size:10px;max-width:76px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${app.escapeHtml(tr.title)}</span>`;
        c.onclick = () => { currentAsset = tr; render({ sbTitle, sbActions, sbContent, stage }); };
        gal.appendChild(c);
      });
    }
  }

  return { render };
})();
