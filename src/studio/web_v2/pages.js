import {$, time, escapeHTML as esc} from "./state.js";
import {dominant} from "./analytics.js";
import {palette} from "./pitch.js";

export const workspaces = [
  ["overview", "◈", "Overview"], ["studio", "▷", "Match Studio"],
  ["players", "♙", "Players"], ["clips", "▤", "Clips & moments"],
  ["quality", "◉", "Data quality"], ["exports", "↗", "Exports"],
  ["settings", "⚙", "Workspace settings"]
];
const pct = (n, d) => d ? (100 * n / d).toFixed(1) + "%" : "Unavailable";
const metric = (label, value) => `<div><small>${label}</small><strong>${value}</strong></div>`;
const heading = (title, description) => `<div class="page-heading"><div><h1>${title}</h1><p>${description}</p></div></div>`;

// All pages are views of saved results or separate human notes, with explicit scope.
export function renderPage(state, overview, notes, actions) {
  const root = $("pageContent"), t = overview.totals, fps = overview.metadata.fps;
  const tracks = overview.tracks.filter(t => t.id != null && (!state.team || dominant(t.team_counts) === state.team));
  const name = esc(state.match.replaceAll("_", " "));
  if (state.page === "overview") {
    root.innerHTML = heading("Match overview", "Explore the saved analysis, review its coverage, and return to the exact source frame in Match Studio.") +
      `<div class="overview-hero"><div><small>SAVED ANALYSIS</small><h2>${name}</h2><p class="muted">${time(overview.metadata.frame_count, fps)} · ${overview.metadata.width} × ${overview.metadata.height} · ${fps.toFixed(2)} fps</p></div><button class="primary" data-action="studio">Open Match Studio →</button></div>` +
      `<div class="metrics-strip">${metric("Analysed frames", t.frames.toLocaleString())}${metric("Original tracklets", t.unique_tracklets.toLocaleString())}${metric("Mapped observations", pct(t.mapped_observations, t.player_observations))}${metric("Ball candidate availability", pct(t.frames_with_ball, t.frames))}</div>` +
      `<div class="page-columns"><div class="surface"><h2>Review the match</h2><p>Structure describes visible players. Space shows the density of saved estimated positions. Motion displays selected tracklet samples. Vision exposes detection and mapping coverage.</p><div class="page-actions" style="margin-top:20px"><button data-action="space">Explore space</button><button data-action="players">Browse tracklets</button></div></div><div class="surface"><h2>Evidence before interpretation</h2><p>Original tracklets are not verified player identities. Mapping availability does not establish positional accuracy. Ball observations have unverified active-ball identity. Physical performance and event metrics remain unavailable.</p><button style="margin-top:20px" data-action="quality">Review data quality →</button></div></div>`;
  } else if (state.page === "players") {
    root.innerHTML = heading("Player tracklets", "Saved local IDs, including officials and unknown roles. Select a row to inspect its first observed source frame. Team filter applies.") +
      `<div class="table-wrap"><table class="data-table"><thead><tr><th>Tracklet</th><th>Dominant team / role</th><th>Visible samples</th><th>Mapping</th><th>Source interval</th><th></th></tr></thead><tbody>${tracks.sort((a,b)=>b.observations-a.observations).map(tr=>`<tr><td><span class="track-dot" style="background:${palette[dominant(tr.team_counts)]||palette.UNKNOWN}"></span>#${tr.id}</td><td>${esc(dominant(tr.team_counts))}<br><small>${esc(dominant(tr.role_counts))}</small></td><td>${tr.visible_frames}</td><td>${pct(tr.mapped_observations,tr.observations)}</td><td>${time(tr.first_frame,fps)} – ${time(tr.last_frame,fps)}</td><td><button data-track="${tr.id}">Inspect →</button></td></tr>`).join("")}</tbody></table></div>`;
  } else if (state.page === "clips") {
    root.innerHTML = heading("Clips & moments", "Local analyst notes linked to source frames. Saved clips are interval references; they do not create new video files.") +
      `<div class="page-actions"><button data-action="moment">Save current moment</button><button data-action="clip">Save current interval</button><button data-action="notes">Export notes JSON</button></div><div style="margin-top:20px">` +
      [...notes.clips.map(c=>({ ...c,kind:"clip",frame:c.start })), ...notes.moments.map(m=>({...m,kind:"moment"}))].sort((a,b)=>a.frame-b.frame).map(n=>
        `<article class="clip-card"><div><h3>${esc(n.title||"Untitled "+n.kind)}</h3><p>${time(n.frame,fps)}${n.kind==="clip"?" – "+time(n.end,fps):""} · ${esc(n.note||"")}</p><span class="tags">${esc(n.tags||"")}</span></div><div class="actions"><button data-note="${n.id}" data-kind="${n.kind}">Open</button><button data-remove="${n.id}" data-kind="${n.kind}">Remove</button></div></article>`
      ).join("") + (!notes.clips.length&&!notes.moments.length?`<div class="empty-state">Save a moment or select an interval in Match Studio to begin your review.</div>`:"") + "</div>";
  } else if (state.page === "quality") {
    root.innerHTML = heading("Data quality", "Coverage and heuristic diagnostics across saved analysed frames. These figures measure availability, not independent accuracy.") +
      `<div class="surface">${[["Mapping available",t.frames_with_mapping,t.frames],["Ball candidate present",t.frames_with_ball,t.frames],["Mapped player observations",t.mapped_observations,t.player_observations],["Unknown / other team observations",t.unknown_team_observations,t.player_observations]].map(([label,n,d])=>`<div class="quality-row"><span>${label}</span><div class="meter"><span style="width:${d?100*n/d:0}%"></span></div><span>${pct(n,d)}</span></div>`).join("")}<p style="margin-top:20px">Tracking risk on the timeline marks low confidence, unknown roles or overlapping boxes. These are review triggers. Dense identity labels, independent calibration references and ball absence labels are still needed.</p></div>`;
  } else if (state.page === "exports") {
    root.innerHTML = heading("Exports", "Download original saved outputs or export separate analyst notes. Source predictions remain unchanged.") +
      `<div class="surface">${Object.entries(overview.exports).map(([name,url])=>`<div class="settings-row"><div><h3>${esc(name)}</h3><p>Original registered analysis artifact</p></div><a href="${esc(url)}" download>Download ↗</a></div>`).join("")}<div class="settings-row"><div><h3>Analyst notes</h3><p>Drawings, moments and interval references as JSON</p></div><button data-action="notes">Export JSON</button></div><p style="margin-top:16px">Video clip rendering and automated analysis-job execution are not yet available in this workspace.</p></div>`;
  } else if (state.page === "settings") {
    root.innerHTML = heading("Workspace settings", "Display controls for this browser session. All processing uses the saved results.") +
      `<div class="surface"><div class="settings-row"><div><h3>Workspace layout</h3><p>Keep video and tactical context together.</p></div><select id="settingsLayout">${["balanced","side","video","pitch","stacked"].map(v=>`<option ${state.layout===v?"selected":""}>${v}</option>`).join("")}</select></div><div class="settings-row"><div><h3>Player Inspector</h3><p>Show selection details alongside the footage.</p></div><button data-action="inspector">${state.inspector?"Hide":"Show"}</button></div><div class="settings-row"><div><h3>Local notes</h3><p>Stored in this browser; export JSON to retain a portable copy.</p></div><button data-action="notes">Export backup</button></div><p style="margin-top:18px">Football and futsal share the workspace. Futsal model outputs remain experimental pending indoor-footage validation.</p></div>`;
    $("settingsLayout").onchange=e=>actions.layout(e.target.value);
  }
  root.querySelectorAll("[data-action]").forEach(b=>b.onclick=()=>actions[b.dataset.action]?.());
  root.querySelectorAll("[data-track]").forEach(b=>b.onclick=()=>actions.track(Number(b.dataset.track)));
  root.querySelectorAll("[data-note]").forEach(b=>b.onclick=()=>actions.openNote(b.dataset.kind,b.dataset.note));
  root.querySelectorAll("[data-remove]").forEach(b=>b.onclick=()=>actions.removeNote(b.dataset.kind,b.dataset.remove));
}
