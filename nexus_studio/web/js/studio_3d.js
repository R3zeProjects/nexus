/* Nexus Code — 3D Model Studio (Generate, Image->3D Depth, Remesh, UV Texturing, PBR Map Baking) */

window.Studio3D = (() => {
  let currentAsset = null;
  let currentMesh = null;
  let bakedMaps = null; // { normal, ao, height, roughness }
  let subTab = "create"; // create | remesh | texture | bake
  let wireframe = false;
  let autoRotate = true;
  let rotY = 0.6, rotX = 0.35, zoom = 3.4;
  let animId = 0;

  function startViewport(canvas) {
    if (animId) cancelAnimationFrame(animId);
    const ctx = canvas.getContext("2d");
    let dragging = false, lx = 0, ly = 0;

    canvas.onmousedown = (e) => { dragging = true; lx = e.clientX; ly = e.clientY; autoRotate = false; };
    window.addEventListener("mouseup", () => { dragging = false; });
    canvas.onmousemove = (e) => {
      if (!dragging) return;
      rotY += (e.clientX - lx) * 0.01;
      rotX = Math.max(-1.4, Math.min(1.4, rotX + (e.clientY - ly) * 0.01));
      lx = e.clientX; ly = e.clientY;
    };
    canvas.onwheel = (e) => {
      e.preventDefault();
      zoom = Math.max(1.4, Math.min(8.0, zoom + e.deltaY * 0.002));
    };

    function hexToRgb(h) {
      h = (h || "#4f8cff").replace("#", "");
      return [parseInt(h.slice(0,2),16)||80, parseInt(h.slice(2,4),16)||140, parseInt(h.slice(4,6),16)||255];
    }

    function frame() {
      if (!document.body.contains(canvas)) return;
      const w = canvas.width = canvas.clientWidth || 720;
      const h = canvas.height = canvas.clientHeight || 480;
      ctx.fillStyle = "#14141a";
      ctx.fillRect(0, 0, w, h);

      if (autoRotate) rotY += 0.008;
      const cy = Math.cos(rotY), sy = Math.sin(rotY);
      const cx = Math.cos(rotX), sx = Math.sin(rotX);
      const fov = Math.min(w, h) * 0.92;

      const project = (x, y, z) => {
        const x1 = x * cy - z * sy;
        const z1 = x * sy + z * cy;
        const y2 = y * cx - z1 * sx;
        const z2 = y * sx + z1 * cx + zoom;
        const inv = fov / Math.max(0.2, z2);
        return [w * 0.5 + x1 * inv, h * 0.5 - y2 * inv, z2, x1, y2];
      };

      ctx.strokeStyle = "rgba(255,255,255,0.06)";
      ctx.lineWidth = 1;
      for (let g = -3; g <= 3; g++) {
        const a = project(g * 0.6, -1.1, -1.8), b = project(g * 0.6, -1.1, 1.8);
        ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
        const c = project(-1.8, -1.1, g * 0.6), d = project(1.8, -1.1, g * 0.6);
        ctx.beginPath(); ctx.moveTo(c[0], c[1]); ctx.lineTo(d[0], d[1]); ctx.stroke();
      }

      if (currentMesh && currentMesh.vertices?.length) {
        const verts = currentMesh.vertices;
        const faces = currentMesh.faces;
        const [br, bg, bb] = hexToRgb(currentMesh.color);
        const proj = verts.map((v) => project(v[0], v[1], v[2]));

        const tris = [];
        for (let i = 0; i < faces.length; i++) {
          const [i0, i1, i2] = faces[i];
          const p0 = proj[i0], p1 = proj[i1], p2 = proj[i2];
          if (!p0 || !p1 || !p2) continue;
          const depth = (p0[2] + p1[2] + p2[2]) / 3;
          const ux = p1[3] - p0[3], uy = p1[4] - p0[4], uz = p1[2] - p0[2];
          const vx = p2[3] - p0[3], vy = p2[4] - p0[4], vz = p2[2] - p0[2];
          let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx;
          const nl = Math.hypot(nx, ny, nz) || 1;
          nx /= nl; ny /= nl; nz /= nl;
          const light = Math.max(0.18, Math.abs(nx * 0.45 + ny * 0.72 - nz * 0.52));
          tris.push({ p0, p1, p2, depth, light });
        }
        tris.sort((a, b) => b.depth - a.depth);

        for (const t of tris) {
          ctx.beginPath();
          ctx.moveTo(t.p0[0], t.p0[1]);
          ctx.lineTo(t.p1[0], t.p1[1]);
          ctx.lineTo(t.p2[0], t.p2[1]);
          ctx.closePath();
          if (wireframe) {
            ctx.strokeStyle = `rgb(${br},${bg},${bb})`;
            ctx.lineWidth = 0.8;
            ctx.stroke();
          } else {
            const r = Math.min(255, Math.round(br * t.light + 22));
            const g = Math.min(255, Math.round(bg * t.light + 22));
            const b = Math.min(255, Math.round(bb * t.light + 28));
            ctx.fillStyle = `rgb(${r},${g},${b})`;
            ctx.fill();
            ctx.strokeStyle = "rgba(0,0,0,0.12)";
            ctx.lineWidth = 0.5;
            ctx.stroke();
          }
        }
      }
      animId = requestAnimationFrame(frame);
    }
    animId = requestAnimationFrame(frame);
  }

  async function render({ sbTitle, sbActions, sbContent, stage }) {
    const app = window.NexusApp;
    const sys = app.state.system || {};
    sbTitle.textContent = "3D MODEL STUDIO";

    const allAssets = await app.refreshAssets();
    const models = allAssets.filter((a) => a.kind === "model3d");
    const images = allAssets.filter((a) => a.kind === "image");

    sbContent.innerHTML = `
      <div class="grid-2" style="margin-bottom:10px;gap:4px">
        <button class="btn-secondary btn-sm" id="t3d-create" style="${subTab==="create"?"border-color:var(--accent)":""}">🧊 Create</button>
        <button class="btn-secondary btn-sm" id="t3d-remesh" style="${subTab==="remesh"?"border-color:var(--accent)":""}">🕸 Remesh</button>
        <button class="btn-secondary btn-sm" id="t3d-texture" style="${subTab==="texture"?"border-color:var(--accent)":""}">🎨 Texture</button>
        <button class="btn-secondary btn-sm" id="t3d-bake" style="${subTab==="bake"?"border-color:var(--accent)":""}">🔥 Bake PBR</button>
      </div>
      <div id="m3d-sb-body"></div>
    `;

    document.getElementById("t3d-create").onclick = () => { subTab = "create"; render({ sbTitle, sbActions, sbContent, stage }); };
    document.getElementById("t3d-remesh").onclick = () => { subTab = "remesh"; render({ sbTitle, sbActions, sbContent, stage }); };
    document.getElementById("t3d-texture").onclick = () => { subTab = "texture"; render({ sbTitle, sbActions, sbContent, stage }); };
    document.getElementById("t3d-bake").onclick = () => { subTab = "bake"; render({ sbTitle, sbActions, sbContent, stage }); };

    const sb = document.getElementById("m3d-sb-body");

    const tools = sys.models_summary?.tools || {};
    const neural3dReady = tools["3d.neural"]?.ready;

    if (subTab === "create") {
      sb.innerHTML = `
        ${!neural3dReady ? `<div class="asset-card" style="border-color:var(--amber);margin-bottom:8px;font-size:11px">
          <b>⚠ Native Neural 3D model required.</b>
          <div style="margin-top:4px">Download <b>OpenAI Shap-E</b> or <b>TripoSR</b> (MIT) in <b>📦 Models</b> for true text/image-to-3D meshes, or switch Mode below to Parametric Primitive.</div>
          <button class="btn-secondary btn-sm" id="m3d-open-models" style="margin-top:6px">📦 Open Models</button>
        </div>` : ""}

        <label class="field-label">3D Generation Mode</label>
        <select id="m3d-gen-mode">
          <option value="neural_3d">🧠 Native Neural 3D (Model Required)</option>
          <option value="parametric">📐 Parametric Primitive (Procedural)</option>
        </select>

        <label class="field-label">3D Prompt</label>
        <textarea id="m3d-prompt" rows="2" placeholder="e.g. A drinking glass cup, sci-fi spaceship, ceramic mug...">${app.escapeHtml(window.Studio3D.prefillPrompt || "A clear glass drinking cup")}</textarea>

        <div class="grid-2">
          <div><label class="field-label">Steps (Neural)</label><input type="number" id="m3d-steps" value="32" min="16" max="64" /></div>
          <div><label class="field-label">Guidance (CFG)</label><input type="number" id="m3d-cfg" value="15.0" step="0.5" min="1" max="25" /></div>
        </div>

        <label class="field-label">Parametric Preset (Procedural Mode)</label>
        <select id="m3d-preset">
          <option value="auto">Auto (from prompt)</option>
          ${(sys.model3d_presets || ["spaceship","crystal","castle_tower","tree","torus_knot","terrain","vase","robot_head","planet"]).map((p) => `<option value="${p}">${p}</option>`).join("")}
        </select>
        <div class="grid-2">
          <div><label class="field-label">Base Color</label><input type="color" id="m3d-color" value="#38bdf8" style="height:30px;padding:2px;" /></div>
          <div><label class="field-label">Scale</label><input type="number" id="m3d-scale" value="1.0" step="0.1" min="0.3" max="2.5" /></div>
        </div>
        <div class="grid-2">
          <div><label class="field-label">Metallic</label><input type="range" id="m3d-metal" min="0" max="1" step="0.05" value="0.35" /></div>
          <div><label class="field-label">Roughness</label><input type="range" id="m3d-rough" min="0" max="1" step="0.05" value="0.35" /></div>
        </div>
        <div class="grid-2">
          <div><label class="field-label">Twist</label><input type="range" id="m3d-twist" min="-2.5" max="2.5" step="0.1" value="0" /></div>
          <div><label class="field-label">Surface Noise</label><input type="range" id="m3d-noise" min="0" max="1" step="0.05" value="0" /></div>
        </div>
        <button class="btn-primary" id="m3d-gen-btn" style="width:100%;margin-top:10px;">🧊 Generate 3D Mesh</button>

        <div style="margin-top:14px;border-top:1px solid var(--border);padding-top:10px;">
          <div class="field-label" style="margin-top:0">🖼 IMAGE TO 3D DEPTH RELIEF</div>
          <select id="m3d-img-src">
            ${images.map((im) => `<option value="${im.id}">${app.escapeHtml(im.title)}</option>`).join("") || "<option value=''>Generate or upload an image first</option>"}
          </select>
          <div class="grid-2" style="margin-top:6px">
            <div><label class="field-label">Grid Res</label><input type="number" id="m3d-img-res" value="56" min="24" max="96" step="8" /></div>
            <div><label class="field-label">Depth Scale</label><input type="number" id="m3d-img-depth" value="0.55" min="0.1" max="1.5" step="0.05" /></div>
          </div>
          <button class="btn-secondary" id="m3d-from-img-btn" style="width:100%;margin-top:8px;">🖼 Build 3D Relief (DPT)</button>
        </div>
      `;
      window.Studio3D.prefillPrompt = "";
    } else if (subTab === "remesh") {
      sb.innerHTML = `
        <div class="asset-meta" style="margin-bottom:8px">Active mesh: <b>${currentAsset ? app.escapeHtml(currentAsset.title) : "none"}</b></div>
        <label class="field-label">Remesh Algorithm</label>
        <select id="rm-mode">
          <option value="subdivide">Subdivide (1->4 Triangle Split)</option>
          <option value="voxel">Voxel Retopo (Vertex Clustering)</option>
          <option value="smooth">Laplacian Smooth Only</option>
        </select>
        <div class="grid-2">
          <div><label class="field-label">Subdivide Levels</label><input type="number" id="rm-levels" value="1" min="1" max="2" /></div>
          <div><label class="field-label">Smooth Iters</label><input type="number" id="rm-smooth" value="2" min="0" max="10" /></div>
        </div>
        <label class="field-label">Voxel Size (for Voxel Retopo)</label>
        <input type="number" id="rm-voxel" value="0.14" step="0.02" min="0.03" max="0.5" />
        <button class="btn-primary" id="rm-run-btn" style="width:100%;margin-top:10px;">🕸 Apply Remesh</button>
      `;
    } else if (subTab === "texture") {
      sb.innerHTML = `
        <div class="asset-meta" style="margin-bottom:8px">Active mesh: <b>${currentAsset ? app.escapeHtml(currentAsset.title) : "none"}</b></div>
        <label class="field-label">UV Projection</label>
        <select id="tx-uv">
          <option value="box">Triplanar Box (Hard-Surface)</option>
          <option value="spherical">Spherical</option>
          <option value="planar">Planar</option>
        </select>
        <label class="field-label">Procedural PBR Style</label>
        <select id="tx-style">
          ${(sys.model3d_textures || ["scifi_panel","brushed_metal","stone","wood","cyber_grid","crystal"]).map((s) => `<option value="${s}">${s}</option>`).join("")}
        </select>
        <label class="field-label">Or Bind Image Asset as Albedo</label>
        <select id="tx-img">
          <option value="">Use procedural PBR style above</option>
          ${images.map((im) => `<option value="${im.id}">${app.escapeHtml(im.title)}</option>`).join("")}
        </select>
        <div class="grid-2">
          <div><label class="field-label">Tint Color</label><input type="color" id="tx-color" value="${currentAsset?.meta?.color || "#38bdf8"}" style="height:30px;padding:2px;" /></div>
          <div><label class="field-label">Roughness</label><input type="number" id="tx-rough" value="0.35" step="0.05" min="0" max="1" /></div>
        </div>
        <button class="btn-primary" id="tx-run-btn" style="width:100%;margin-top:10px;">🎨 Apply UV &amp; Embed Texture</button>
      `;
    } else {
      sb.innerHTML = `
        <div class="asset-meta" style="margin-bottom:8px">Bakes Normal, Ambient Occlusion (AO), Height/Displacement, and Roughness maps in UV space.</div>
        <label class="field-label">Bake Resolution</label>
        <select id="bk-res"><option value="256">256 x 256 (Fast)</option><option value="512" selected>512 x 512 (Standard)</option><option value="1024">1024 x 1024 (High)</option></select>
        <label class="field-label">UV Projection</label>
        <select id="bk-uv"><option value="box">Triplanar Box</option><option value="spherical">Spherical</option><option value="planar">Planar</option></select>
        <button class="btn-primary" id="bk-run-btn" style="width:100%;margin-top:10px;">🔥 Bake PBR Maps (4 PNGs)</button>
      `;
    }

    stage.innerHTML = `
      <div class="studio-stage">
        <div class="studio-toolbar">
          <div class="row">
            <strong>🧊 Interactive 3D Viewport</strong>
            <span class="pill-tag" id="m3d-info">${currentAsset ? `${currentAsset.meta?.vertices} verts · ${currentAsset.meta?.triangles} tris` : "Drag to orbit · Wheel to zoom"}</span>
          </div>
          <div class="row">
            <button class="btn-secondary btn-sm" id="m3d-wire">Wireframe: ${wireframe ? "ON" : "OFF"}</button>
            <button class="btn-secondary btn-sm" id="m3d-spin">Auto-Spin: ${autoRotate ? "ON" : "OFF"}</button>
            <button class="btn-secondary btn-sm" id="m3d-val-btn">✓ Validate</button>
            <button class="btn-secondary btn-sm" id="m3d-lod-btn">📐 Auto-LOD</button>
            ${currentAsset ? `<a class="btn-primary btn-sm" href="${currentAsset.url}" download style="text-decoration:none">⬇ .GLB</a>` : ""}
            ${currentAsset?.meta?.obj_url ? `<a class="btn-secondary btn-sm" href="${currentAsset.meta.obj_url}" download style="text-decoration:none">⬇ .OBJ</a>` : ""}
          </div>
        </div>
        <div class="studio-canvas-area" style="padding:0">
          <canvas id="viewport-3d"></canvas>
          <div class="hud-3d">LMB Drag: Orbit · Wheel: Zoom · glTF 2.0 + UV + PBR Bake</div>
          ${bakedMaps ? `<div style="position:absolute;bottom:10px;right:10px;background:rgba(18,18,24,0.92);border:1px solid var(--border);border-radius:8px;padding:8px;display:flex;gap:8px;">
            ${Object.entries(bakedMaps).map(([k, m]) => `<a href="${m.url}" download style="text-decoration:none;text-align:center;color:var(--text);font-size:10px"><img src="${m.url}" style="width:68px;height:68px;border-radius:4px;display:block;border:1px solid var(--border)"/>${k.toUpperCase()}</a>`).join("")}
          </div>` : ""}
        </div>
        <div class="gallery-strip" id="m3d-gallery"></div>
      </div>
    `;

    startViewport(document.getElementById("viewport-3d"));

    const gal = document.getElementById("m3d-gallery");
    models.forEach((m) => {
      const c = document.createElement("div");
      c.className = `thumb-card ${currentAsset?.id === m.id ? "active" : ""}`;
      c.style.padding = "6px";
      c.innerHTML = `<span style="font-size:20px">🧊</span><span style="font-size:10px;text-align:center;max-width:76px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${app.escapeHtml(m.title)}</span>`;
      c.onclick = () => { currentAsset = m; render({ sbTitle, sbActions, sbContent, stage }); };
      gal.appendChild(c);
    });

    document.getElementById("m3d-wire").onclick = (e) => { wireframe = !wireframe; e.target.textContent = `Wireframe: ${wireframe ? "ON" : "OFF"}`; };
    document.getElementById("m3d-spin").onclick = (e) => { autoRotate = !autoRotate; e.target.textContent = `Auto-Spin: ${autoRotate ? "ON" : "OFF"}`; };
    document.getElementById("m3d-val-btn").onclick = async () => {
      if (!currentAsset) return app.toast("Create a 3D mesh first", "err");
      const v = await app.api("/api/3d/validate", { method: "POST", body: JSON.stringify({ asset_id: currentAsset.id }) });
      app.toast(`Mesh: ${v.triangles} tris | Euler χ=${v.euler_characteristic} | ${v.bounds_m.x}x${v.bounds_m.y}x${v.bounds_m.z}m | watertight=${v.watertight} | orient_conflict=${v.orientation_conflict}`, v.non_manifold_edges === 0 ? "ok" : "err");
    };
    document.getElementById("m3d-lod-btn").onclick = async () => {
      if (!currentAsset) return app.toast("Create a 3D mesh first", "err");
      const r = await app.api("/api/3d/lod", { method: "POST", body: JSON.stringify({ asset_id: currentAsset.id }) });
      app.toast(`Generated LOD0 (${r.lods.lod0.meta.triangles}), LOD1 (${r.lods.lod1.meta.triangles}), LOD2 (${r.lods.lod2.meta.triangles})`, "ok");
      render({ sbTitle, sbActions, sbContent, stage });
    };

    const generate = async () => {
      const btn = document.getElementById("m3d-gen-btn");
      if (btn) btn.disabled = true;
      try {
        const res = await app.api("/api/3d/generate", {
          method: "POST",
          body: JSON.stringify({
            generation_mode: document.getElementById("m3d-gen-mode")?.value || "neural_3d",
            num_inference_steps: Number(document.getElementById("m3d-steps")?.value || 32),
            guidance_scale: Number(document.getElementById("m3d-cfg")?.value || 15.0),
            prompt: document.getElementById("m3d-prompt")?.value || "A clear glass drinking cup",
            preset: document.getElementById("m3d-preset")?.value || "auto",
            color: document.getElementById("m3d-color")?.value || "#38bdf8",
            scale: Number(document.getElementById("m3d-scale")?.value || 1.0),
            metallic: Number(document.getElementById("m3d-metal")?.value || 0.35),
            roughness: Number(document.getElementById("m3d-rough")?.value || 0.35),
            twist: Number(document.getElementById("m3d-twist")?.value || 0),
            noise: Number(document.getElementById("m3d-noise")?.value || 0),
          }),
        });
        currentAsset = res.asset;
        currentMesh = res.preview_mesh;
        bakedMaps = null;
        app.toast(`3D mesh ready (${res.asset.meta.triangles} tris)`, "ok");
        render({ sbTitle, sbActions, sbContent, stage });
      } catch (err) {
        app.handleError(err);
      } finally {
        if (btn) btn.disabled = false;
      }
    };

    if (subTab === "create") {
      const om3 = document.getElementById("m3d-open-models");
      if (om3) om3.onclick = () => app.switchMode("models");
      document.getElementById("m3d-gen-btn").onclick = generate;
      document.getElementById("m3d-from-img-btn").onclick = async () => {
        const aid = document.getElementById("m3d-img-src").value;
        if (!aid) return app.toast("Generate or upload an image first", "err");
        try {
          const res = await app.api("/api/3d/from_image", {
            method: "POST",
            body: JSON.stringify({
              asset_id: aid,
              resolution: Number(document.getElementById("m3d-img-res").value),
              depth_scale: Number(document.getElementById("m3d-img-depth").value),
              color: document.getElementById("m3d-color").value,
            }),
          });
          currentAsset = res.asset;
          currentMesh = res.preview_mesh;
          app.toast(`3D Relief created (${res.asset.meta.triangles} tris)`, "ok");
          render({ sbTitle, sbActions, sbContent, stage });
        } catch (err) { app.handleError(err); }
      };
    } else if (subTab === "remesh") {
      document.getElementById("rm-run-btn").onclick = async () => {
        if (!currentAsset) return app.toast("Create a 3D mesh first", "err");
        try {
          const res = await app.api("/api/3d/remesh", {
            method: "POST",
            body: JSON.stringify({
              asset_id: currentAsset.id,
              mode: document.getElementById("rm-mode").value,
              levels: Number(document.getElementById("rm-levels").value),
              smooth_iters: Number(document.getElementById("rm-smooth").value),
              voxel_size: Number(document.getElementById("rm-voxel").value),
            }),
          });
          currentAsset = res.asset;
          currentMesh = res.preview_mesh;
          app.toast(`Remesh complete: ${res.asset.meta.vertices} verts · ${res.asset.meta.triangles} tris`, "ok");
          render({ sbTitle, sbActions, sbContent, stage });
        } catch (err) { app.handleError(err); }
      };
    } else if (subTab === "texture") {
      document.getElementById("tx-run-btn").onclick = async () => {
        if (!currentAsset) return app.toast("Create a 3D mesh first", "err");
        try {
          const res = await app.api("/api/3d/texture", {
            method: "POST",
            body: JSON.stringify({
              asset_id: currentAsset.id,
              uv_mode: document.getElementById("tx-uv").value,
              style: document.getElementById("tx-style").value,
              image_asset_id: document.getElementById("tx-img").value,
              color: document.getElementById("tx-color").value,
              roughness: Number(document.getElementById("tx-rough").value),
            }),
          });
          currentAsset = res.asset;
          currentMesh = res.preview_mesh;
          app.toast("UV unwrapped and PBR texture embedded into GLB", "ok");
          render({ sbTitle, sbActions, sbContent, stage });
        } catch (err) { app.handleError(err); }
      };
    } else if (subTab === "bake") {
      document.getElementById("bk-run-btn").onclick = async () => {
        if (!currentAsset) return app.toast("Create a 3D mesh first", "err");
        try {
          const res = await app.api("/api/3d/bake", {
            method: "POST",
            body: JSON.stringify({
              asset_id: currentAsset.id,
              resolution: Number(document.getElementById("bk-res").value),
              uv_mode: document.getElementById("bk-uv").value,
            }),
          });
          bakedMaps = res.maps;
          app.toast(`Baked 4 PBR maps (${res.resolution}px) in ${res.elapsed_s}s`, "ok");
          render({ sbTitle, sbActions, sbContent, stage });
        } catch (err) { app.handleError(err); }
      };
    }

    // Do not auto-trigger neural 3D on tab open when model is not installed (avoid surprise 409)
    if (!currentMesh && subTab === "create" && neural3dReady) generate();
  }

  return { render, prefillPrompt: "" };
})();
