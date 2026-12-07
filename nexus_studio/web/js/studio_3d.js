/* Nexus Code — 3D Model Studio (Parametric/Prompt Mesh Generator + Zero-Dep 60FPS 3D Viewport + GLB/OBJ Export) */

window.Studio3D = (() => {
  let currentAsset = null;
  let currentMesh = null; // { vertices, faces, normals, color }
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

      // Draw studio floor grid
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

        // Painter's algorithm sort
        const tris = [];
        for (let i = 0; i < faces.length; i++) {
          const [i0, i1, i2] = faces[i];
          const p0 = proj[i0], p1 = proj[i1], p2 = proj[i2];
          if (!p0 || !p1 || !p2) continue;
          const depth = (p0[2] + p1[2] + p2[2]) / 3;
          // Screen-space face normal for Lambert + Specular shading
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
      <label class="field-label">3D Prompt</label>
      <textarea id="m3d-prompt" rows="2" placeholder="e.g. Sci-fi spaceship fighter, crystal spire, medieval castle tower...">${app.escapeHtml(window.Studio3D.prefillPrompt || "Sleek sci-fi spaceship fighter")}</textarea>

      <label class="field-label">Geometry Preset</label>
      <select id="m3d-preset">
        <option value="auto">Auto (from prompt)</option>
        ${(sys.model3d_presets || ["spaceship","crystal","castle_tower","tree","torus_knot","terrain","vase","robot_head","planet"]).map((p) => `<option value="${p}">${p}</option>`).join("")}
      </select>

      <div class="grid-2">
        <div><label class="field-label">PBR Color</label><input type="color" id="m3d-color" value="#38bdf8" style="height:30px;padding:2px;" /></div>
        <div><label class="field-label">Scale</label><input type="number" id="m3d-scale" value="1.0" step="0.1" min="0.3" max="2.5" /></div>
      </div>

      <div class="grid-2">
        <div><label class="field-label">Metallic</label><input type="range" id="m3d-metal" min="0" max="1" step="0.05" value="0.35" /></div>
        <div><label class="field-label">Roughness</label><input type="range" id="m3d-rough" min="0" max="1" step="0.05" value="0.35" /></div>
      </div>

      <div class="grid-2">
        <div><label class="field-label">Twist Modifier</label><input type="range" id="m3d-twist" min="-2.5" max="2.5" step="0.1" value="0" /></div>
        <div><label class="field-label">Surface Noise</label><input type="range" id="m3d-noise" min="0" max="1" step="0.05" value="0" /></div>
      </div>

      <button class="btn-primary" id="m3d-gen-btn" style="width:100%;margin-top:10px;">🧊 Generate 3D Mesh (GLB + OBJ)</button>

      <div style="margin-top:14px;border-top:1px solid var(--border);padding-top:10px;">
        <div class="field-label" style="margin-top:0">🖼 IMAGE → 3D DEPTH RELIEF (DPT MiDaS)</div>
        <select id="m3d-img-src">
          ${images.map((im) => `<option value="${im.id}">${app.escapeHtml(im.title)}</option>`).join("") || "<option value=''>Generate/Upload an image first</option>"}
        </select>
        <div class="grid-2" style="margin-top:6px">
          <div><label class="field-label">Grid Res</label><input type="number" id="m3d-img-res" value="56" min="24" max="96" step="8" /></div>
          <div><label class="field-label">Depth Scale</label><input type="number" id="m3d-img-depth" value="0.55" min="0.1" max="1.5" step="0.05" /></div>
        </div>
        <button class="btn-secondary" id="m3d-from-img-btn" style="width:100%;margin-top:8px;">🖼 Build 3D Relief from Image</button>
      </div>
    `;
    window.Studio3D.prefillPrompt = "";

    stage.innerHTML = `
      <div class="studio-stage">
        <div class="studio-toolbar">
          <div class="row">
            <strong>🧊 Interactive 3D Viewport</strong>
            <span class="pill-tag" id="m3d-info">${currentAsset ? `${currentAsset.meta?.vertices} verts · ${currentAsset.meta?.triangles} tris` : "Drag to orbit · Scroll to zoom"}</span>
          </div>
          <div class="row">
            <button class="btn-secondary btn-sm" id="m3d-wire">Wireframe: ${wireframe ? "ON" : "OFF"}</button>
            <button class="btn-secondary btn-sm" id="m3d-spin">Auto-Spin: ${autoRotate ? "ON" : "OFF"}</button>
            ${currentAsset ? `<a class="btn-primary btn-sm" href="${currentAsset.url}" download style="text-decoration:none">⬇ .GLB</a>` : ""}
            ${currentAsset?.meta?.obj_url ? `<a class="btn-secondary btn-sm" href="${currentAsset.meta.obj_url}" download style="text-decoration:none">⬇ .OBJ</a>` : ""}
          </div>
        </div>
        <div class="studio-canvas-area" style="padding:0">
          <canvas id="viewport-3d"></canvas>
          <div class="hud-3d">LMB Drag: Orbit · Wheel: Zoom · PBR glTF 2.0 Ready</div>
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
      c.innerHTML = `<span style="font-size:20px">🧊</span><span style="font-size:10px;text-align:center">${app.escapeHtml(m.title)}</span>`;
      c.onclick = () => {
        document.getElementById("m3d-preset").value = m.meta?.preset || "auto";
        document.getElementById("m3d-gen-btn").click();
      };
      gal.appendChild(c);
    });

    document.getElementById("m3d-wire").onclick = (e) => {
      wireframe = !wireframe;
      e.target.textContent = `Wireframe: ${wireframe ? "ON" : "OFF"}`;
    };
    document.getElementById("m3d-spin").onclick = (e) => {
      autoRotate = !autoRotate;
      e.target.textContent = `Auto-Spin: ${autoRotate ? "ON" : "OFF"}`;
    };

    const generate = async () => {
      const btn = document.getElementById("m3d-gen-btn");
      btn.disabled = true;
      try {
        const res = await app.api("/api/3d/generate", {
          method: "POST",
          body: JSON.stringify({
            prompt: document.getElementById("m3d-prompt").value,
            preset: document.getElementById("m3d-preset").value,
            color: document.getElementById("m3d-color").value,
            scale: Number(document.getElementById("m3d-scale").value),
            metallic: Number(document.getElementById("m3d-metal").value),
            roughness: Number(document.getElementById("m3d-rough").value),
            twist: Number(document.getElementById("m3d-twist").value),
            noise: Number(document.getElementById("m3d-noise").value),
          }),
        });
        currentAsset = res.asset;
        currentMesh = res.preview_mesh;
        app.toast(`3D mesh ready (${res.asset.meta.triangles} tris · GLB + OBJ)`, "ok");
        render({ sbTitle, sbActions, sbContent, stage });
      } catch (err) {
        app.toast(err.message, "err");
      } finally {
        btn.disabled = false;
      }
    };

    document.getElementById("m3d-gen-btn").onclick = generate;
    document.getElementById("m3d-from-img-btn").onclick = async () => {
      const aid = document.getElementById("m3d-img-src").value;
      if (!aid) return app.toast("Generate or upload an image first", "err");
      const btn = document.getElementById("m3d-from-img-btn");
      btn.disabled = true;
      btn.textContent = "⏳ Estimating depth...";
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
        app.toast(`3D Depth Relief ready (${res.asset.meta.triangles} tris · ${res.asset.meta.depth_model})`, "ok");
        render({ sbTitle, sbActions, sbContent, stage });
      } catch (err) {
        app.handleError(err);
      } finally {
        btn.disabled = false;
      }
    };
    if (!currentMesh) generate();
  }

  return { render, prefillPrompt: "" };
})();
