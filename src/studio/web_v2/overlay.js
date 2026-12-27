import {color} from "./pitch.js";

// Render source-sized overlays; CSS positioning follows the contained video rectangle.
export function drawOverlay(canvas, frame, state, history = []) {
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  canvas.dataset.frame = frame?.frame ?? "";
  if (!state.overlay || !frame) return;
  const scale = Math.max(.5, canvas.width / 1920);
  const people = frame.players.filter(p => !state.team || p.team === state.team);
  ctx.lineWidth = 3 * scale;
  for (const p of people) {
    if (!p.contact || !p.box) continue;
    const {x, y} = p.contact, [a, b, c, d] = p.box;
    const selected = state.selected.includes(p.original_track_id);
    const uncertain = (p.quality.overlap != null && p.quality.overlap >= .35) ||
      (p.confidence.detection != null && p.confidence.detection < .3);
    const r = Math.max(8 * scale, Math.min(28 * scale, (d - b) * .26));
    ctx.strokeStyle = color(p);
    ctx.setLineDash(uncertain ? [7 * scale, 5 * scale] : []);
    if (state.visual === "Diagnostics") ctx.strokeRect(a, b, c - a, d - b);
    else for (const angle of [.1, 1.1]) {
      ctx.beginPath(); ctx.ellipse(x, y, r, r * .29, 0, angle * Math.PI, (angle + .8) * Math.PI); ctx.stroke();
    }
    ctx.setLineDash([]);
    if (selected) {
      ctx.strokeStyle = "white"; ctx.beginPath();
      ctx.ellipse(x, y, r + 5 * scale, r * .29 + 4 * scale, 0, 0, Math.PI * 2); ctx.stroke();
    }
    const label = String(p.original_track_id ?? "?") + (uncertain ? " ?" : "");
    ctx.font = `bold ${20 * scale}px Segoe UI`;
    const width = ctx.measureText(label).width + 12 * scale;
    const lx = Math.max(0, Math.min(canvas.width - width, x + r + 3 * scale));
    const ly = Math.max(0, Math.min(canvas.height - 28 * scale, y));
    ctx.fillStyle = "#10121be8"; ctx.fillRect(lx, ly, width, 28 * scale);
    ctx.fillStyle = color(p); ctx.fillText(label, lx + 6 * scale, ly + 21 * scale);
  }
  if (state.visual === "Analyst") for (const id of state.selected) {
    ctx.strokeStyle = "#ffffffbb"; ctx.beginPath(); let last = null;
    for (const f of history.filter(f => f.frame <= frame.frame && f.frame > frame.frame - 30)) {
      const p = f.players.find(p => p.original_track_id === id);
      if (!p?.contact) { last = null; continue; }
      const {x, y} = p.contact;
      if (last !== null && f.frame === last + 1 && !f.cut) ctx.lineTo(x, y);
      else ctx.moveTo(x, y);
      last = f.frame;
    }
    ctx.stroke();
  }
  if (frame.ball) {
    const [x, y] = frame.ball.point;
    ctx.strokeStyle = "#09090f"; ctx.fillStyle = "white"; ctx.beginPath();
    ctx.moveTo(x - 7 * scale, y - 25 * scale); ctx.lineTo(x + 7 * scale, y - 25 * scale);
    ctx.lineTo(x, y - 12 * scale); ctx.closePath(); ctx.fill(); ctx.stroke();
  }
}

export function fitOverlay(video, canvas) {
  if (!video.videoWidth) return;
  // Match the panel to native footage so the full image fills it without cropping.
  const aspect = video.videoWidth + " / " + video.videoHeight;
  if (video.parentElement.style.getPropertyValue("--footage-aspect") !== aspect)
    video.parentElement.style.setProperty("--footage-aspect", aspect);
  const scale = Math.min(video.clientWidth / video.videoWidth, video.clientHeight / video.videoHeight);
  canvas.style.width = video.videoWidth * scale + "px";
  canvas.style.height = video.videoHeight * scale + "px";
  canvas.style.left = (video.clientWidth - video.videoWidth * scale) / 2 + "px";
  canvas.style.top = (video.clientHeight - video.videoHeight * scale) / 2 + "px";
}
