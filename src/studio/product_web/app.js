// Product navigation reuses frame-indexed services. No visualization action starts inference.
const $ = id => document.getElementById(id);
const esc = value => String(value ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const sections = {
  overview:["Overview","See the game clearly.","A single home for your footage, positional evidence and analysis workflow."],
  projects:["Matches","Your matches.","Choose a match to start reviewing. Analyze its shape and movement from the same workspace."],
  import:["Import & processing","Bring the footage.","Inspect a short local clip, then explicitly start analysis when you are ready."],
  match:["Match analysis","Every frame in context.","Review synchronized source footage, observed pitch positions and independently controlled overlays."],
  players:["Player analytics","Follow the movement.","Explore accepted observations within a shot. Track IDs remain unverified player identities."],
  teams:["Team analytics","Read the visible shape.","Compare positional structure with explicit coverage. Broadcast-visible players are a subset of a team."],
  tactical:["Tactical analysis","Structure. Space. Movement.","Open the tactical workspace with reusable presets and source-frame context."],
  corrections:["Calibration & corrections","Review before interpreting.","Correct a visible player's team or role, group a line, and inspect independent calibration evidence."],
  reports:["Reports & exports","Make the evidence useful.","Create a print-ready report from supported data. Keep source frames, uncertainty and coverage attached."],
  settings:["Settings","A workspace that fits.","Manage presentation, project labels and local privacy."],
  research:["Research & diagnostics","Keep the evidence close.","Calibration, benchmarks and research remain accessible without interrupting match review."]
};
const params = new URLSearchParams(location.search);
let library = {projects:[],uploads:[]}, section = sections[params.get("section")] && params.get("section")!=="overview" ? params.get("section") : "projects";
let key = params.get("match") || "", frame = Math.max(0, Number(params.get("frame")) || 0), interval = null, pageRevision = 0;
let upload = null, jobTimer = null;
const project = () => library.projects.find(p => p.analysis_id === key);
const message = text => { $("status").textContent = text; };
const format = n => n == null ? "Unavailable" : typeof n === "number" ? n.toFixed(2) : String(n);
function table(headers, rows) {
  return '<div class="table-scroll"><table><thead><tr>' + headers.map(h=>`<th>${esc(h)}</th>`).join("") + '</tr></thead><tbody>' + rows.map(row=>'<tr>'+row.map(v=>`<td>${esc(format(v))}</td>`).join("")+'</tr>').join("") + '</tbody></table></div>';
}
function panel(title, body) {return `<section class="panel"><h2>${esc(title)}</h2>${body}</section>`;}
function workspace(kind="tactical", preset="", extra={}) {
  return `/${kind === "studio" ? "v2" : "tactical"}/?` + new URLSearchParams({match:key,frame, ...(preset?{preset}:{}),...extra});
}
function link(title, kind="tactical", preset="") {return `<a class="button" href="${esc(workspace(kind,preset))}">${esc(title)} ↗</a>`;}
async function api(url, data) {
  const response = await fetch(url, data === undefined ? {} : {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(data)});
  if(response.status === 401){location.href="/login?"+new URLSearchParams({next:location.pathname+location.search});throw Error("Log in to continue.");}
  const result=await response.json();
  if(!response.ok) throw Error(result.error || "The local operation could not be completed.");
  return result;
}
function run(action) {return async event => {const b=event?.currentTarget; if(b?.tagName==="BUTTON")b.disabled=true;message("");try{await action(event);}catch(e){message(e.message);}finally{if(b?.tagName==="BUTTON")b.disabled=false;}};}
function updateUrl() {history.replaceState({},"", "/app/?"+new URLSearchParams({section,match:key,frame}));}
function navigate(next) {
  if(next==="match"){location.href=workspace("studio");return;}
  if(next==="tactical"){location.href=workspace();return;}
  section=next==="overview"?"projects":next;interval=null;updateUrl();render();
}
async function reload() {
  library=await api("/api/product/library");
  if(!project()) key=library.projects.find(p=>!p.archived)?.analysis_id || library.projects[0]?.analysis_id || "";
  $("project").replaceChildren(...library.projects.map(p=>new Option((p.archived?"Archived · ":"")+(p.title||p.analysis_id),p.analysis_id)));
  $("project").value=key; updateUrl();
}
function requireProject() {
  if(project())return true;
  $("page").innerHTML=panel("Start with a clip",'<p>No analyzed project is available yet. Import an MP4 or WebM, inspect it, then choose Run analysis. Short clips keep local processing manageable.</p><button id="emptyImport" class="primary">Import footage</button>');
  $("emptyImport").onclick=()=>navigate("import");return false;
}
function render() {
  ++pageRevision;message("");clearTimeout(jobTimer);document.body.dataset.section=section;
  const [name,title,subtitle]=sections[section];
  $("title").textContent=title;$("subtitle").textContent=subtitle;$("sectionName").textContent=name;document.title=name+" | CHAAL";$("eyebrow").textContent=name.toUpperCase();
  $("openAnalysis").href=section==="projects"?"/app/?section=import":workspace("studio");
  $("openAnalysis").textContent=section==="projects"?"+ Add footage":"Open match";
  $("openAnalysis").hidden=section==="import"||section==="research"||section==="settings"||(!key&&section!=="projects");
  $("project").closest("label").hidden=["projects","import","research","settings"].includes(section);
  window.dispatchEvent(new Event("chaal:navigation"));
  for(const a of $("navigation").querySelectorAll("a")){if(a.dataset.section===section)a.setAttribute("aria-current","page");else a.removeAttribute("aria-current");}
  ({overview,projects,import:importPage,match:matchPage,players:analytics,teams:analytics,tactical:tacticalPage,corrections,reports,settings,research}[section])();
}
function overview() {
  const active=library.projects.filter(p=>!p.archived);
  $("page").innerHTML='<div class="grid">'+[
    ["YOUR LIBRARY",String(active.length),"Cached match analyses ready to reopen.","projects","Browse projects"],
    ["REVIEW FIRST","Source → evidence","Check visibility, kit classification and pitch alignment.","corrections","Review quality"],
    ["TAKE IT WITH YOU","Reports & exports","Print evidence with coverage and methodological limits.","reports","Build a report"]
  ].map(([tag,value,body,target,action])=>`<section class="panel"><span class="badge">${tag}</span><strong class="big">${value}</strong><p>${body}</p><button data-go="${target}">${action} →</button></section>`).join("")+'</div><br>'+
  panel("From footage to understanding",'<ol class="help-list"><li><strong>Import & inspect.</strong> Choose football or futsal; inspect decoding and frame count.</li><li><strong>Process once.</strong> Explicitly start local detection and tracking. Reopening and changing visual layers reuse cached observations.</li><li><strong>Review quality.</strong> Correct classifications and review separate calibration landmarks.</li><li><strong>Explore.</strong> Inspect visible-player geometry, trajectories and occupancy over a chosen interval.</li><li><strong>Export.</strong> Generate a report with source frames, coverage and limitations.</li></ol>')+
  '<div class="pair">'+panel("Continue the selected match",project()?`<h3>${esc(project().title||key)}</h3><p>${esc(project().sport)} · ${project().metadata.frame_count} source frames · ${esc(project().status)}</p><div class="actions">${link("Tactical analysis")}${link("Match Studio","studio")}</div>`:'<p>Import footage to start your first project.</p>')+
  panel("What the data can tell you",'<p>Centroids, width, depth and hulls describe accepted visible outfield positions. Heatmaps summarize observation time. Geometric regions describe proximity.</p><p>Physical performance, possession, passing and verified formations remain unavailable. Ustad is specified; open-ended analyst chat is planned.</p><a href="/app/docs/FEATURE_MATRIX.md" target="_blank">Read the complete feature matrix ↗</a>')+'</div>';
  for(const b of document.querySelectorAll("[data-go]"))b.onclick=()=>navigate(b.dataset.go);
}
function projects() {
  $("page").innerHTML='<nav class="library-menu" aria-label="Library options"><a aria-current="page" href="/app/?section=projects">Matches</a><a href="/app/?section=settings">Settings</a><a href="/app/?section=research">Help & diagnostics</a></nav><br>'+'<div class="toolbar"><button id="addProject" hidden>+ Add footage</button><label class="check"><input id="showArchived" type="checkbox"> Show archived projects</label></div><div id="projectCards" class="grid"></div>';
  $("addProject").onclick=()=>navigate("import");
  function cards(){
    const shown=library.projects.filter(p=>!p.archived||$("showArchived").checked);
    $("projectCards").innerHTML=shown.map(p=>`<section class="panel project-card"><span class="badge">${esc(p.archived?"ARCHIVED":p.sport.toUpperCase())}</span><h2>${esc(p.title||p.analysis_id)}</h2><p>${esc(p.collection||"Unfiled")} · ${p.metadata.frame_count} frames<br>${esc(p.source_name)}<br>Cache available · ${p.calibration_sidecar?"Calibration sidecar present; frame checks apply":"Projection validation pending"}</p><small>${p.sport==="futsal"?"Indoor vision remains experimental.":"Player identities and mapping remain estimates."}</small><div class="actions"><button class="primary" data-open="${esc(p.analysis_id)}">Open match</button><button data-edit="${esc(p.analysis_id)}">Details</button><button data-archive="${esc(p.analysis_id)}">${p.archived?"Restore":"Archive"}</button></div></section>`).join("") || '<div class="empty">Your library is empty. Import a short clip to begin.</div>';
    for(const b of document.querySelectorAll("[data-open]"))b.onclick=()=>{key=b.dataset.open;frame=0;$("project").value=key;location.href=workspace("studio");};
    for(const b of document.querySelectorAll("[data-edit]"))b.onclick=()=>{key=b.dataset.edit;$("project").value=key;navigate("settings");};
    for(const b of document.querySelectorAll("[data-archive]"))b.onclick=run(async()=>{
      const id=b.dataset.archive,p=library.projects.find(p=>p.analysis_id===id);
      if(!p.archived){const dialog=$("confirmArchive");dialog.showModal();const value=await new Promise(resolve=>dialog.addEventListener("close",()=>resolve(dialog.returnValue),{once:true}));if(value!=="archive")return;}
      await api("/api/product/project",{match:id,details:{archived:!p.archived}});await reload();cards();
    });
  }
  $("showArchived").onchange=cards;cards();
}
function importPage() {
  $("page").innerHTML='<div class="pair">'+panel("Add a local match clip",'<p>MP4 (H.264) or WebM · up to 2 GB. Analysis supports clips up to 9,000 frames. Start with a short sequence.</p><div class="stack"><label>Footage<input id="importFile" type="file" accept=".mp4,.webm"></label><label>Sport<select id="importSport"><option value="football">Football</option><option value="futsal">Futsal · experimental</option></select></label></div><div class="actions"><button id="inspect" class="primary">Upload & inspect</button><button id="process" hidden>Run analysis</button></div><progress id="progress" hidden></progress><p id="importState" role="status"></p><pre id="inspection"></pre>')+
    panel("What happens next",'<ol class="help-list"><li>The file is copied into local storage and inspected for usable frames.</li><li>Run analysis starts the existing local pipeline. It may take several minutes. One job runs at a time.</li><li>Successful analysis appears in the library and reuses cached data when reopened.</li><li>Review classification and calibration before using metric estimates.</li></ol><p>No media leaves this computer through this workflow. All local accounts share the same library. Analysis cannot currently be cancelled or resumed automatically after interruption.</p>')+'</div>'+panel("Import and analysis history",'<div id="uploadHistory"></div>');
  function history(){
    $("uploadHistory").innerHTML=library.uploads.length?table(["Clip","Sport","Inspection","Processing"],library.uploads.map(u=>[u.filename,u.sport,u.status,u.job.status||"Not started"])):'<p>No clips imported through this application yet.</p>';
  }history();
  const currentRevision=pageRevision;
  function fail(e){message(e.message);$("inspect").disabled=false;$("process").disabled=false;$("progress").hidden=true;}
  $("inspect").onclick=()=>{
    const file=$("importFile").files[0];upload=null;$("process").hidden=true;
    if(!file||!file.size||file.size>2*1024**3||!/[.](mp4|webm)$/i.test(file.name))return fail(Error("Choose a playable MP4 or WebM up to 2 GB."));
    const xhr=new XMLHttpRequest();xhr.open("POST","/api/uploads?"+new URLSearchParams({sport:$("importSport").value}));xhr.setRequestHeader("X-File-Name",encodeURIComponent(file.name));
    $("inspect").disabled=true;$("progress").hidden=false;$("progress").max=file.size;$("progress").value=0;$("importState").textContent="Uploading to local storage…";
    xhr.upload.onprogress=e=>{if(currentRevision===pageRevision)$("progress").value=e.loaded;};
    xhr.upload.onload=()=>{if(currentRevision===pageRevision){$("importState").textContent="Inspecting video decoding…";$("progress").removeAttribute("value");}};
    xhr.onerror=()=>{if(currentRevision===pageRevision)fail(Error("Upload interrupted. Check the local server."));};
    xhr.onload=async()=>{if(currentRevision!==pageRevision)return;try{const d=JSON.parse(xhr.responseText);if(xhr.status!==201)throw Error(d.error||"Import failed");upload=d;$("inspect").disabled=false;$("progress").hidden=true;const p=d.preflight,m=p.metadata;$("inspection").textContent=[d.filename,`${m.width} × ${m.height} · ${m.frame_count} frames`,...(p.warnings||[])].join("\n");$("process").hidden=!p.can_attempt||m.frame_count>9000;$("importState").textContent=$("process").hidden?"This file needs review or a shorter clip before analysis.":"Inspection complete. Starting analysis uses local compute.";await reload();history();}catch(e){fail(e);}};
    xhr.send(file);
  };
  async function watch(id, start=false){
    $("process").disabled=true;$("progress").hidden=false;$("progress").removeAttribute("value");
    try{
      const response=await fetch("/api/jobs/"+id,start?{method:"POST",headers:{"X-Studio-Action":"analyse"}}:{}),d=await response.json();
      if(!response.ok)throw Error(d.error||"Cannot read analysis status");if(pageRevision!==currentRevision)return;
      $("importState").textContent=d.status==="running"?`Processing ${d.frames} frames locally. You may navigate away; return here to check progress.`:d.status;
      if(d.status==="running"){jobTimer=setTimeout(()=>watch(id),2000);return;}
      $("progress").hidden=true;await reload();history();
      if(d.status==="complete"){key=d.analysis_id;$("project").value=key;$("process").hidden=false;$("process").disabled=false;$("process").textContent="Open analysis";$("process").onclick=()=>navigate("match");}
      else throw Error(d.error||"Analysis did not complete. Uploaded footage is preserved.");
    }catch(e){if(pageRevision===currentRevision)fail(e);}
  }
  $("process").onclick=()=>{if(upload)watch(upload.upload_id,true);};
  const running=library.uploads.find(u=>u.job.status==="running");if(running)watch(running.upload_id);
  for(const id of ["importFile","importSport"])$(id).onchange=()=>{upload=null;$("process").hidden=true;};
}
function matchPage() {
  if(!requireProject())return;
  $("page").innerHTML='<div class="pair">'+panel("Synchronized match review",`<p>Source video, player markers and the 2D pitch follow the decoded source frame. Seek, step one frame, adjust playback speed or view fullscreen in Tactical Analytics.</p><div class="actions">${link("Open synchronized analysis")}${link("Open Match Studio","studio")}</div>`)+
    panel("Current project",table(["Property","Value"],[["Project",project().title||key],["Sport",project().sport],["Source frames",String(project().metadata.frame_count)],["Frame rate",project().metadata.fps+" fps"],["Cache","Available · visualization reuses saved observations"],["Projection",project().calibration_sidecar?"Per-frame review checks apply":"Independent calibration review pending"]]))+'</div>'+panel("Choose a review mode",'<div class="actions">'+link("Original + pitch","tactical","Clean broadcast")+link("Standard tracking","tactical","Player tracking")+link("Team structure","tactical","Team structure")+'</div><p>Use the View selector for untouched original footage, markers, broadcast overlay, 2D pitch or synchronized comparison. Individual layers can be customized independently.</p>')+
    panel("Quality comes with the picture",'<p>Broadcast geometry is withheld whenever the exact frame has not passed independent calibration. Experimental saved 2D positions can still be explored with visible coverage. Goalkeepers, referees, unknown teams and rejected mapping are excluded from outfield team metrics.</p>');
}
function intervalControls(){return '<div class="toolbar"><label>Start frame<input id="rangeStart" type="number" min="0" value="0"></label><label>End frame<input id="rangeEnd" type="number" min="0" value="'+Math.min(89,project().metadata.frame_count-1)+'"></label><label>Team<select id="filterTeam"><option value="">Both teams</option><option value="TEAM_1">'+esc(project().team_a||"Team A")+'</option><option value="TEAM_2">'+esc(project().team_b||"Team B")+'</option></select></label><label>Track ID · optional<input id="filterPlayer" type="number" min="0" placeholder="All"></label><button id="calculate" class="primary">Analyze saved interval</button></div>';}
function analytics() {
  if(!requireProject())return;
  $("page").innerHTML=panel("Interval and selection",intervalControls()+'<p>Up to 1,801 source frames. Team geometry keeps all accepted observations; track summaries and occupancy follow the filters.</p>')+'<div id="analyticsResult" class="notice">Choose an interval to calculate cached positional evidence.</div>';
  $("calculate").onclick=run(async()=>{
    const revision=pageRevision;
    const q=new URLSearchParams({match:key,start:$("rangeStart").value,end:$("rangeEnd").value,team:$("filterTeam").value,players:$("filterPlayer").value});
    message("Calculating saved observations…");const d=await api("/tactical/api/interval?"+q);if(revision!==pageRevision)return;interval=d;message("");
    $("analyticsResult").className="";
    const teams=Object.entries(d.teams).map(([t,s])=>[t,String(s.available_frames),s.means.width_metres,s.means.depth_metres,s.means.rms_radius_metres,s.means.convex_hull_area_square_metres]);
    $("analyticsResult").innerHTML=panel("Coverage and context",`<p>${d.frame_count} frames · ${d.heatmap.player_seconds.toFixed(2)} accepted player-seconds · ${d.tracks.length} shot/team-scoped tracklets. Experimental mapping and classification; incomplete visibility.</p>`)+
      panel("Team comparison · visible outfield subsets",teams.length?table(["Team","Usable frames","Width m","Depth m","RMS radius m","Hull m²"],teams):'<p>Team geometry unavailable: insufficient accepted outfield observations.</p>')+
      '<div class="pair">'+panel("Accepted occupancy",'<canvas id="density" width="840" height="560" aria-label="Filtered normalized occupancy"></canvas><p>Observation-time density; not possession. Zero accepted observations produces an empty map.</p>')+panel("Average positions & movement",'<canvas id="paths" class="screens" width="840" height="560" aria-label="Average positions and trajectories"></canvas><p>Paths stop at gaps. Shot-scoped tracklets are never merged across cuts.</p>')+'</div>'+
      panel("Player observations",d.tracks.length?table(["Track","Team","Shot / epoch","Observations","Observed s","Average x m","Average y m","RMS deviation m"],d.tracks.map(t=>[String(t.track_id),t.team,t.shot+" / "+t.cut_epoch,String(t.observations),t.observed_seconds,...t.average_position,t.rms_deviation_metres])):'<p>No accepted mapped players in this selection.</p>')+
      '<div class="actions"><a class="button" href="/tactical/export.json?'+esc(q)+'">JSON</a><a class="button" href="/tactical/export.csv?'+esc(q)+'">Player CSV</a><button id="densityPng">Heatmap PNG</button>'+link("Inspect frame-level geometry")+'</div>';
    const ctx=$("density").getContext("2d"),h=d.heatmap,max=Math.max(...h.probability)||1;ctx.fillStyle="#10241d";ctx.fillRect(0,0,840,560);
    h.probability.forEach((v,i)=>{if(!v)return;ctx.fillStyle=`rgba(196,181,253,${v/max})`;ctx.fillRect(i%h.columns*840/h.columns,Math.floor(i/h.columns)*560/h.rows,840/h.columns+1,560/h.rows+1);});
    drawTracks($("paths"),d);$("densityPng").onclick=()=>{const a=document.createElement("a");a.href=$("density").toDataURL();a.download="chaal-occupancy.png";a.click();};
  });
  for(const id of ["rangeStart","rangeEnd","filterTeam","filterPlayer"])$(id).onchange=()=>{$("analyticsResult").innerHTML='<p class="notice">Selection changed. Analyze again to update the evidence.</p>';interval=null;};
}
function drawTracks(canvas,d) {
  const c=canvas.getContext("2d"),g=d.geometry,xy=p=>[30+(p[0]/g.length+.5)*780,30+(p[1]/g.width+.5)*500];
  c.fillStyle="#10241d";c.fillRect(0,0,840,560);c.strokeStyle="#749083";c.strokeRect(30,30,780,500);c.beginPath();c.moveTo(420,30);c.lineTo(420,530);c.stroke();
  for(const t of d.tracks){c.strokeStyle=c.fillStyle=t.team==="TEAM_1"?"#c4b5fd":"#34d399";let prev=null;for(const p of t.points){const a=xy([p.x,p.y]);if(prev&&p.frame===prev.frame+1){c.beginPath();c.moveTo(...prev.xy);c.lineTo(...a);c.stroke();}prev={frame:p.frame,xy:a};}const a=xy(t.average_position);c.beginPath();c.arc(...a,6,0,Math.PI*2);c.fill();c.font="13px Segoe UI";c.fillText(String(t.track_id),a[0]+9,a[1]);}
}
function tacticalPage() {
  if(!requireProject())return;
  const presets=[["Clean broadcast","Minimal player halos and source footage."],["Player tracking","Track IDs, player halos and diagnostic boxes."],["Team structure","Visible hulls, centroids and dimensions."],["Defensive structure","Spatial line candidates and pitch zones."],["Attacking structure","Spatial line candidates and hypothetical corridors."],["Team compactness","Visible spread, dimensions and centroids."],["Player movement","Recent paths and movement direction."],["Spatial proximity","Geometric regions around visible accepted players."],["Calibration diagnostics","Original comparison and source pixel diagnostics."]];
  $("page").innerHTML='<div class="notice">Presets select supported visual layers. They do not detect an attacking or defensive phase. Projected geometry requires independent current-frame validation.</div><div class="grid">'+presets.map(([name,description])=>panel(name,`<p>${description}</p><div class="actions">${link("Open preset","tactical",name)}</div>`)).join("")+'</div>';
}
async function corrections() {
  if(!requireProject())return;const revision=pageRevision;
  $("page").innerHTML=panel("Classification review",'<div class="toolbar"><label>Source frame<input id="reviewFrame" type="number" min="0" value="'+frame+'"></label><button id="loadFrame">Load frame</button><label class="check"><input id="uncertainOnly" type="checkbox"> Uncertain classifications only</label></div><div id="reviewBody">Loading cached observations…</div>')+
    panel("Independent pitch landmark review",'<p>Ten prepared source images across three clips. Confirm visible landmarks independently of fitting annotations, identify yourself as reviewer, and export the separate JSON. Never guess occluded or uncertain intersections.</p><div class="actions"><a class="button" href="/app/review/review.html" target="_blank">Open landmark review ↗</a><a href="/app/docs/CALIBRATION_VALIDATION_REPORT.md" target="_blank">Read calibration evidence ↗</a></div><details><summary>Validate and activate a reviewed calibration</summary><p>Only prepared clip/method combinations are available. The gate checks source identity, separate holdouts and maximum error. Existing sidecars cannot be overwritten. Accepted frames do not validate their neighbours.</p><div class="toolbar"><label>Exported review JSON<input id="reviewJson" type="file" accept=".json"></label><label>Predeclared method<select id="calibrationMethod"><option value="direct_reference">Direct reference</option><option value="incremental">Incremental ORB</option><option value="turf_reference">Turf reference</option><option value="periodic_reference">Periodic reference</option><option value="adaptive_hybrid">Adaptive hybrid</option><option value="PnLCalib_cached">Semantic anchor</option></select></label><button id="activateCalibration">Validate reviewed frames</button></div></details>')+
    panel("Correction history",'<div id="reviewHistory"></div>');
  let reviewerName="",reviewReason="";
  async function load(){
    reviewerName=$("reviewer")?.value||reviewerName;reviewReason=$("reviewReason")?.value||reviewReason;
    const i=Number($("reviewFrame").value);message("Loading source-frame evidence…");const b=await api("/api/product/frame?"+new URLSearchParams({match:key,frame:i}));if(pageRevision!==revision)return;frame=i;updateUrl();message("");
    const uncertain=p=>p.team==="UNKNOWN"||p.role==="UNKNOWN"||p.team_confidence==null||p.team_confidence<.6;
    const people=b.source.players.filter(p=>!$("uncertainOnly").checked||uncertain(p));
    $("reviewBody").innerHTML='<div class="pair"><div><img class="screens" style="max-width:100%" alt="Source-frame player IDs" src="/api/product/snapshot?'+esc(new URLSearchParams({match:key,frame:i,revision:Date.now()}))+'"><p class="muted">'+esc(b.source.calibration.reason)+'</p></div><div><div class="form-grid"><label>Track<select id="reviewTrack">'+people.map(p=>`<option value="${esc(p.track_id)}">Track ${esc(p.track_id)} · ${esc(p.team)} · ${esc(p.role)}</option>`).join("")+'</select></label><label>Team<select id="reviewTeam"><option>TEAM_1</option><option>TEAM_2</option><option>UNKNOWN</option></select></label><label>Role<select id="reviewRole"><option>OUTFIELD_PLAYER</option><option>GOALKEEPER</option><option>REFEREE</option><option>UNKNOWN</option></select></label><label>Reviewer<input id="reviewer" maxlength="80" autocomplete="name"></label></div><label>Reason / evidence<input id="reviewReason" maxlength="500" placeholder="Describe the visible kit or role evidence"></label><div class="actions"><button id="saveCorrection" class="primary">Save frame correction</button></div><p>Edits apply only to this frame, shot and source-bound tracklet. Original predictions stay intact. Missing confidence is flagged for review; the 0.6 review filter is a triage threshold.</p><details><summary>Manual tactical-line group</summary><label>Visible track IDs · comma-separated<input id="groupIds" placeholder="3, 6, 12"></label><label>Group label<input id="groupLabel" maxlength="60" placeholder="Reviewed line"></label><button id="saveGroup">Save frame group</button><p>Manual groups are analyst annotations, separate from automatic formation candidates.</p></details></div></div>';
    $("reviewer").value=reviewerName;$("reviewReason").value=reviewReason;
    const chosen=()=>people.find(p=>p.track_id===Number($("reviewTrack").value));
    const select=()=>{const p=chosen();if(p){$("reviewTeam").value=p.team;$("reviewRole").value=p.role;}$("saveCorrection").disabled=!p;};$("reviewTrack").onchange=select;select();
    const base=()=>({match:key,frame:i,reviewer:$("reviewer").value,reason:$("reviewReason").value});
    $("saveCorrection").onclick=run(async()=>{await api("/api/product/review",{...base(),track_id:Number($("reviewTrack").value),changes:{team:$("reviewTeam").value,role:$("reviewRole").value}});await load();message("Correction saved. Both workspaces refresh from the review ledger.");});
    $("saveGroup").onclick=run(async()=>{await api("/api/product/review",{...base(),kind:"group",label:$("groupLabel").value,track_ids:$("groupIds").value.split(",").map(v=>Number(v.trim()))});await load();message("Manual frame group saved; enable Manual groups in Tactical Analytics.");});
    const history=await api("/api/product/history?"+new URLSearchParams({match:key}));if(pageRevision!==revision)return;
    $("reviewHistory").innerHTML=history.length?history.slice().reverse().map(e=>`<div class="event">${e.active?`<button data-revert="${esc(e.id)}">Undo</button>`:""}<strong>${esc(e.kind)} · frame ${e.frame}</strong><p>${esc(e.reviewer)} · ${esc(e.reason)}<br>${esc(e.created_utc)} · ${e.active?"Active":"Reverted / audit event"}</p></div>`).join(""):'<p>No human corrections recorded for this project.</p>';
    for(const button of document.querySelectorAll("[data-revert]"))button.onclick=run(async()=>{await api("/api/product/review",{...base(),kind:"revert",target:button.dataset.revert});await load();message("Undo recorded. Previous source-bound state restored.");});
  }
  $("loadFrame").onclick=run(load);$("uncertainOnly").onchange=run(load);
  $("activateCalibration").onclick=run(async()=>{const file=$("reviewJson").files[0];if(!file||file.size>2*1024**2)throw Error("Choose an exported review JSON up to 2 MB.");const result=await api("/api/product/calibration",{match:key,method:$("calibrationMethod").value,review:JSON.parse(await file.text())});message(result.accepted_frames.length+" independently reviewed frames admitted. Other frames remain withheld.");await reload();});
  try{await load();}catch(e){if(pageRevision===revision)message(e.message);}
}
async function reports() {
  if(!requireProject())return;const revision=pageRevision;
  $("page").innerHTML=panel("Create a printable analysis report",intervalControls()+'<p>Reports support 1–300 cached frames per document. Includes team comparison, occupancy, average positions, gap-aware movement, shape and a source-linked image. Select Print / Save as PDF in the generated report.</p>')+
    panel("Saved report exports",'<div id="savedReports">Loading…</div>')+panel("Other export formats",'<p>Tactical Analytics retains JSON, player/team CSV, pitch PNG and heatmap PNG controls. Match Studio retains its source analysis exports and annotations. Existing bounded video exports remain available through the documented local command; a background video export UI is deferred.</p><div class="actions">'+link("Open tactical exports")+'<a href="/app/docs/BROADCAST_OVERLAY_GUIDE.md" target="_blank">Video export guide ↗</a></div>');
  $("calculate").textContent="Generate report";
  async function list(){const saved=await api("/api/product/reports");if(pageRevision!==revision)return;$("savedReports").innerHTML=saved.filter(r=>r.analysis_id===key).reverse().map(r=>`<div class="event"><strong>Frames ${r.start}–${r.end}</strong> <small>${esc(r.created_utc)}</small><div class="actions">${["report.html","metrics.json","player_frames.csv","team_frames.csv","average_positions.csv"].map(name=>`<a class="button" target="_blank" href="/api/product/report-file?${esc(new URLSearchParams({id:r.id,name}))}">${name==="report.html"?"Open / print report":esc(name)}</a>`).join("")}</div></div>`).join("")||'<p>No reports generated for this project yet.</p>';}
  $("calculate").onclick=run(async()=>{message("Generating a report from saved observations…");const value=$("filterPlayer").value;await api("/api/product/report",{match:key,start:Number($("rangeStart").value),end:Number($("rangeEnd").value),team:$("filterTeam").value,players:value?[Number(value)]:[]});if(pageRevision!==revision)return;await list();message("Report saved locally. Open it to print or save as PDF.");});
  try{await list();}catch(e){if(pageRevision===revision)message(e.message);}
}
function settings() {
  $("page").innerHTML=panel("Appearance and privacy",'<p>The match workspace uses one shared dark theme across Review, Analyze and the player/team views. Your match and source frame stay attached when switching modes.</p><p>Local accounts share the same project library and corrections on this computer. Accounts provide a local entry gate; multi-user private workspaces, remote hosting and collaboration require further access controls. Nothing is uploaded by changing settings.</p>');
  if(!project())return;
  const p=project();$("page").innerHTML+=panel("Project details",'<form id="detailsForm"><div class="form-grid">'+[["title","Project name",p.title||key],["collection","Collection",p.collection||"My matches"],["team_a","Team A name",p.team_a||"Team A"],["team_b","Team B name",p.team_b||"Team B"]].map(([id,label,value])=>`<label>${label}<input name="${id}" value="${esc(value)}" required maxlength="120"></label>`).join("")+`<label>Team A colour<input name="colour_a" type="color" value="${esc(p.colour_a||"#a78bfa")}"></label><label>Team B colour<input name="colour_b" type="color" value="${esc(p.colour_b||"#34d399")}"></label></div><div class="actions"><button class="primary">Save project details</button></div></form><p>Labels and colours are presentation settings. Sport and pitch dimensions come from the analyzed source configuration; changing labels does not reprocess a match.</p>`);
  $("detailsForm").onsubmit=run(async event=>{event.preventDefault();await api("/api/product/project",{match:key,details:Object.fromEntries(new FormData(event.currentTarget))});await reload();message("Project details saved.");});
}
function research() {
  const docs=[["FEATURE_MATRIX.md","Feature status"],["CALIBRATION_VALIDATION_REPORT.md","Calibration measurements"],["CALIBRATION_BENCHMARKS.md","Calibration benchmarks"],["PERFORMANCE_BENCHMARKS.md","Cache performance"],["CHAAL_ARCHITECTURE.md","Application architecture"],["FINAL_VALIDATION_REPORT.md","Final validation"],["KNOWN_LIMITATIONS.md","Known limitations"],["CHAAL_USER_GUIDE.md","User guide"]];
  $("page").innerHTML=panel("Research status",'<p>Calibration estimates, ball experiments and historical tracking research remain preserved. This phase adds no model training, dataset downloads or persistent-ball research. Research results do not automatically become validated production outputs.</p><div class="actions"><a class="button" href="/app/review/review.html" target="_blank">Prepared calibration review ↗</a></div>')+'<div class="grid">'+docs.map(([file,title])=>panel(title,`<a href="/app/docs/${file}" target="_blank">Read evidence ↗</a>`)).join("")+'</div>';
}
for(const [id,[name]] of Object.entries(sections)){
  const a=document.createElement("a");a.href="/app/?section="+id;a.dataset.section=id;a.innerHTML='<span>'+String(Object.keys(sections).indexOf(id)+1).padStart(2,"0")+'</span>'+esc(name);a.onclick=e=>{e.preventDefault();navigate(id);};$("navigation").append(a);
}
function setTheme(value){document.documentElement.dataset.theme=value;localStorage.setItem("chaal.product.theme",value);$("theme").textContent=value==="light"?"Dark theme":"Light theme";}
setTheme("dark");
$("theme").onclick=()=>setTheme(document.documentElement.dataset.theme==="light"?"dark":"light");
$("project").onchange=()=>{key=$("project").value;frame=0;interval=null;updateUrl();render();};
$("logout").onclick=run(async()=>{await api("/auth/logout",{});location.href="/";});
try{await reload();render();}catch(e){message(e.message);}
window.chaal={navigate,reload,get library(){return library;},get section(){return section;},get project(){return key;}};
