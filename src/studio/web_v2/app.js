import {connectClips} from "./clips.js";
import {mountUstad} from "./ustad.js";
import {store, $, time, escapeHTML as esc} from "./state.js";
import {data} from "./data.js";
import {PitchRenderer, geometry} from "./pitch.js";
import {Timeline} from "./timeline.js";
import {AnalystNotes, editor} from "./annotations.js";
import {dominant} from "./analytics.js";
import {drawOverlay, fitOverlay} from "./overlay.js";
import {workspaces, renderPage} from "./pages.js";

const video=$("video"), overlay=$("overlay"), pitch=new PitchRenderer($("pitch")), notes=new AnalystNotes();
let overview=null, current=null, density=null, presented=0, epoch=0, densityEpoch=0, seekEpoch=0;
let drawn=null, loadingFrame=null, drawTimes=[], pageRevision="";
store.value.page="studio";
const state=store.value, timeline=new Timeline($("timeline"),store,seek,setRange);
const error=e=>{ $("status").textContent=e.message; toast(e.message); console.error(e); };
function toast(message){$("toast").textContent=message;$("toast").hidden=false;clearTimeout(toast.timer);toast.timer=setTimeout(()=>$("toast").hidden=true,3500)}
function safe(fn){return (...args)=>Promise.resolve().then(()=>fn(...args)).catch(error)}
function pause(){video.pause();store.set({playing:false});$("play").textContent="▶";$("play").setAttribute("aria-label","Play")}
async function togglePlay(){if(!overview)return;if(video.paused){if(state.interval&&(state.frame<state.interval[0]||state.frame>=state.interval[1]))await seek(state.interval[0]);await video.play();store.set({playing:true});$("play").textContent="Ⅱ";$("play").setAttribute("aria-label","Pause")}else pause()}

// The presented source frame controls both canvases. Missing pages clear stale overlays.
function present(mediaTime){
  if(!overview)return;
  presented=mediaTime;
  const frame=Math.max(0,Math.min(overview.metadata.frame_count-1,Math.floor(mediaTime*overview.metadata.fps+1e-5)));
  if(state.interval&&state.playing&&frame>state.interval[1]){
    if($("loop").checked){pause();seek(state.interval[0]).then(togglePlay).catch(error)}else pause();return;
  }
  if(state.frame!==frame)store.value.frame=frame;
  const cached=data.cached(frame);
  if(cached){current=cached;draw();return}
  current=null;draw();
  const token=epoch+":"+Math.floor(frame/300);
  if(loadingFrame===token)return;
  loadingFrame=token;const mine=epoch;
  data.page(Math.floor(frame/300)).then(()=>{if(mine===epoch){loadingFrame=null;current=data.cached(state.frame)||null;draw()}}).catch(e=>{if(mine===epoch){loadingFrame=null;error(e)}});
}
function frameLoop(now,meta){present(meta.mediaTime);video.requestVideoFrameCallback(frameLoop)}
if(video.requestVideoFrameCallback)video.requestVideoFrameCallback(frameLoop);
else video.addEventListener("timeupdate",()=>present(video.currentTime));
video.addEventListener("ended",pause);
// Paused seeks can finish without another compositor callback, especially at frame zero.
function syncPaused(){
  if(!overview||video.seeking||video.readyState<2||!video.currentSrc.endsWith("/media/"+encodeURIComponent(state.match)))return;
  if(video.paused||!video.requestVideoFrameCallback)present(video.currentTime);
  if($("status").textContent.startsWith("Seeking source frame"))
    $("status").textContent=overview.totals.frames.toLocaleString()+" saved frames";
}
video.addEventListener("loadeddata",syncPaused);
video.addEventListener("seeked",syncPaused);
video.addEventListener("error",()=>error(Error("Source video could not be decoded by this browser")));

async function seek(frame){
  if(!overview)return;
  pause();const mine=epoch,request=++seekEpoch;
  frame=Math.max(0,Math.min(overview.metadata.frame_count-1,Math.round(frame)));
  await data.page(Math.floor(frame/300));if(mine!==epoch||request!==seekEpoch)return;
  video.currentTime=frame/overview.metadata.fps+.001;
  // Wait for presentation or completion of a paused seek before drawing.
  $("status").textContent="Seeking source frame "+frame;
}
$("openTactical").onclick=()=>{
  pause();
  $("openTactical").href="/tactical/?"+new URLSearchParams({match:state.match||"",frame:current?.frame??state.frame??0});
};
const initialUstad=new URLSearchParams(location.search).get("ustad");
const ustad=mountUstad({state, seek:safe(seek), pause, getFrame:()=>current,
  getGeometry:()=>overview && geometry(overview.metadata), open:initialUstad!==null,
  readFrame:n=>data.frame(n), getFps:()=>overview?.metadata.fps,
  getCount:()=>overview?.metadata.frame_count});
async function openMatch(id){
  ustad.reset();
  pause();const mine=++epoch;++densityEpoch;++seekEpoch;loadingFrame=null;
  overview=null;current=null;density=null;pageRevision="";
  store.set({match:id,frame:0,selected:[],interval:null,annotationId:null});
  $("status").textContent="Reading saved analysis…";
  const result=await data.open(id);if(mine!==epoch)return;overview=result;
  notes.open(id);timeline.notes=notes;timeline.open(result);
  overlay.width=result.metadata.width;overlay.height=result.metadata.height;
  $("csv").hidden=!result.exports["player_positions.csv"];
  $("csv").href=result.exports["player_positions.csv"]||"#";
  video.preload="auto";video.src="/media/"+encodeURIComponent(id);video.playbackRate=state.speed;
  await data.page(0);if(mine!==epoch)return;
  if(!current&&state.frame===0)current=data.cached(0)||null;
  const ready=()=>{if(mine===epoch){fitOverlay(video,overlay);syncPaused()}};
  if(video.readyState>=2)ready();else video.addEventListener("loadeddata",ready,{once:true});
  $("status").textContent=result.totals.frames.toLocaleString()+" saved frames";
  updateUI();await refreshDensity();window.dispatchEvent(new Event("chaal:navigation"));
}
async function refreshDensity(){
  if(!overview)return;const mine=++densityEpoch,match=state.match;
  const [start,end]=state.interval||[0,overview.metadata.frame_count-1];
  $("refreshDensity").disabled=true;$("spatialCaption").textContent="Reading saved interval observations…";
  try{
    const result=await data.density(start,end,state.team,[...state.selected],geometry(overview.metadata));
    if(mine!==densityEpoch||match!==state.match)return;
    density=result;draw();
  }finally{if(mine===densityEpoch)$("refreshDensity").disabled=false}
}
function setRange(interval){
  if(!overview)return;
  if(interval)interval=interval.map(f=>Math.max(0,Math.min(overview.metadata.frame_count-1,Math.round(f)))).sort((a,b)=>a-b);
  store.set({interval});refreshDensity().catch(error);
}
function select(id,multiple=false){if(id==null)return;store.select(id,multiple);refreshDensity().catch(error)}
function goto(page){if(page!=="studio")pause();store.set({page});pageRevision="";updateUI()}
function setLayout(layout){store.set({layout});$("layout").value=layout;requestAnimationFrame(()=>fitOverlay(video,overlay))}
function updateUI(){
  document.body.classList.toggle("nav-collapsed",!state.sidebar);
  document.body.classList.toggle("no-inspector",!state.inspector);
  $("workspace").dataset.layout=state.layout;
  $("workspaceName").textContent=state.page==="studio"?"Review":workspaces.find(w=>w[0]===state.page)?.[2]||"Review";
  $("analysisPage").hidden=state.page!=="studio";$("pageContent").hidden=state.page==="studio";
  $("timelinePanel").style.visibility=state.page==="studio"?"visible":"hidden";
  $("navigation").querySelectorAll("button").forEach(b=>{b.classList.toggle("active",b.dataset.page===state.page);b.setAttribute("aria-current",b.dataset.page===state.page?"page":"false")});
  $("lenses").querySelectorAll("button").forEach(b=>b.classList.toggle("active",b.dataset.lens===state.lens));
  $("overlayToggle").setAttribute("aria-pressed",String(state.overlay));
  $("pitchLegend").style.display=state.lens==="space"?"flex":"none";
  $("densityControl").hidden=state.lens!=="space";
  $("pitchTitle").textContent={structure:"Visible team structure",space:"Position observation density",motion:"Tracklet paths & averages",vision:"Saved mapping diagnostics"}[state.lens];
  if(overview){
    $("rangeText").textContent=state.interval?time(state.interval[0],overview.metadata.fps)+" – "+time(state.interval[1],overview.metadata.fps):"Whole analysed clip";
    $("scope").textContent=(state.interval?state.interval[1]-state.interval[0]+1:overview.metadata.frame_count)+" source frames";
    if(state.page!=="studio"){
      const revision=epoch+":"+state.page+":"+state.team+":"+notes.drawings.length+":"+notes.clips.length+":"+notes.moments.length+":"+state.layout+":"+state.inspector;
      if(revision!==pageRevision){renderPage(state,overview,notes,actions);pageRevision=revision}
    }
  }
  draw();requestAnimationFrame(()=>fitOverlay(video,overlay));
}
store.addEventListener("change",updateUI);
function draw(){
  if(!overview)return;const began=performance.now();
  const history=[...data.pages.values()].flatMap(p=>p.frames).sort((a,b)=>a.frame-b.frame);
  const paint=current?.ball&&(current.ball.reviewed_paint||localStorage.getItem(paintKey()));
  const ready=video.readyState>=2&&!video.seeking;
  const visible=ready&&current?(paint?{...current,ball:null}:current):null;
  drawOverlay(overlay,visible,state,history);
  if(visible)notes.render(overlay.getContext("2d"),current.frame,"video",p=>p,state.annotationId);
  const g=geometry(overview.metadata);pitch.draw(current,state,g,density);
  if(current)notes.render($("pitch").getContext("2d"),current.frame,"pitch",p=>{const[x,y]=pitch.point(p,g,state.pitchZoom);return{x,y}},state.annotationId);
  timeline.draw();inspector();ustad.sync();
  $("clock").textContent=time(state.frame,overview.metadata.fps);
  $("frameLabel").textContent="Frame "+state.frame;
  $("videoState").textContent=visible?"SOURCE SYNCHRONIZED":current?"WAITING FOR VIDEO":"OBSERVATIONS UNAVAILABLE";
  $("spatialCaption").textContent=density?
    `${density.count.toLocaleString()} position samples · frames ${density.start}–${density.end}${state.lens==="motion"?" · select tracklets to load paths":" · estimated on-camera subset"}`:
    "Saved estimated coordinates · availability is not accuracy";
  $("status").textContent=current?"Saved observations · "+state.match:"No saved observations at this frame";
  drawTimes.push(performance.now()-began);if(drawTimes.length>90)drawTimes.shift();
  $("renderInfo").textContent=(drawTimes.reduce((a,b)=>a+b,0)/drawTimes.length).toFixed(1)+" ms draw · "+data.pages.size+" blocks";
}
function inspector(){
  if(!overview)return;
  const root=$("inspectorBody"),selected=state.selected.at(-1);
  if(selected==null){if(root.dataset.key!=="empty"){root.innerHTML=`<div class="empty-inspector"><div class="big-number">◎</div><p>Select a player on the footage or pitch.</p><p style="margin-top:12px">Shift-click to compare tracklets.</p></div>`;root.dataset.key="empty"}return}
  const tr=overview.tracks.find(t=>t.id===selected),p=current?.players.find(p=>p.original_track_id===selected);
  if(!tr)return;
  const key=[selected,state.frame,p?.team,state.selected.join(","),state.pinned.join(",")].join(":");if(root.dataset.key===key)return;root.dataset.key=key;
  const fps=overview.metadata.fps,coverage=(100*tr.coverage_fraction).toFixed(1);
  root.innerHTML=`<button id="pinTrack" class="pin">${state.pinned.includes(selected)?"Unpin":"Pin"}</button><small>ORIGINAL TRACKLET</small><div class="track-title">#${selected}</div><span class="pill">${esc(p?.team||dominant(tr.team_counts))}</span><span class="pill">${esc(p?.role||dominant(tr.role_counts))}</span><div class="inspector-grid"><div><small>Visible samples</small><strong>${tr.visible_frames}</strong></div><div><small>Mapped samples</small><strong>${tr.mapped_observations}</strong></div><div><small>First seen</small><strong>${time(tr.first_frame,fps)}</strong></div><div><small>Last seen</small><strong>${time(tr.last_frame,fps)}</strong></div></div><div class="inspector-row"><div class="detail-label">Mapping availability · ${coverage}%</div><div class="meter"><span style="width:${coverage}%"></span></div></div><div class="inspector-row"><div class="detail-label">Mean detection confidence</div>${tr.mean_detection_confidence==null?"Unavailable":tr.mean_detection_confidence.toFixed(3)} · model score</div><div class="inspector-row"><div class="detail-label">Current pitch estimate</div>${p?.pitch?p.pitch.x.toFixed(1)+", "+p.pitch.y.toFixed(1)+" m":"Unavailable"}</div><div class="inspector-row"><div class="detail-label">Current detection</div>${p?"Visible saved observation":"No observation at this frame"}</div><button id="jumpFirst">Go to first observation</button><p class="muted" style="margin-top:18px;font-size:10px">Local tracklet, not a verified person identity. Box-bottom contact is estimated. Spatial accuracy remains unvalidated.</p>${state.selected.length>1?`<p style="margin-top:12px">Selected: ${state.selected.map(id=>"#"+id).join(", ")}</p>`:""}`;
  $("pinTrack").onclick=()=>store.set({pinned:state.pinned.includes(selected)?state.pinned.filter(x=>x!==selected):[...state.pinned,selected]});
  $("jumpFirst").onclick=safe(()=>seek(tr.first_frame));
}

// Analyst annotations stay in local browser storage and separate export files.
async function saveMoment(){if(!overview)return;pause();const value=await editor("Save moment",[["title","Title"],["note","Notes","textarea"],["tags","Tags"]]);if(!value)return;notes.moments.push({...value,id:crypto.randomUUID(),frame:state.frame,created:new Date().toISOString()});persistNotes()}
async function saveClip(){if(!overview)return;if(!state.interval){toast("Select an interval on the timeline first");goto("studio");return}pause();const value=await editor("Save interval reference",[["title","Title"],["note","Notes","textarea"],["tags","Tags"]]);if(!value)return;notes.clips.push({...value,id:crypto.randomUUID(),start:state.interval[0],end:state.interval[1],created:new Date().toISOString()});persistNotes()}
function persistNotes(){try{notes.save()}catch{toast("Browser storage unavailable; export notes to keep a copy")}pageRevision="";updateUI()}
const actions={studio:()=>goto("studio"),players:()=>goto("players"),quality:()=>goto("quality"),space:()=>{store.set({lens:"space"});goto("studio")},notes:()=>notes.export(),moment:safe(saveMoment),clip:safe(saveClip),layout:setLayout,inspector:()=>store.set({inspector:!state.inspector}),track:id=>{select(id);goto("studio");seek(overview.tracks.find(t=>t.id===id).first_frame).catch(error)},openNote:(kind,id)=>{const n=(kind==="clip"?notes.clips:notes.moments).find(n=>n.id===id);if(!n)return;goto("studio");if(kind==="clip")setRange([n.start,n.end]);seek(n.frame??n.start).catch(error)},removeNote:(kind,id)=>{const key=kind==="clip"?"clips":"moments";notes[key]=notes[key].filter(n=>n.id!==id);persistNotes()}};
$("navigation").innerHTML=workspaces.map(([id,icon,label])=>`<button data-page="${id}" title="${label}"><span class="nav-icon">${icon}</span><span class="nav-text">${label}</span></button>`).join("");
$("navigation").querySelectorAll("button").forEach(b=>b.onclick=()=>goto(b.dataset.page));
$("match").onchange=safe(e=>openMatch(e.target.value));$("play").onclick=safe(togglePlay);
$("prev").onclick=safe(()=>seek(state.frame-1));$("next").onclick=safe(()=>seek(state.frame+1));
$("speed").onchange=e=>{store.set({speed:Number(e.target.value)});video.playbackRate=state.speed};
$("lenses").onclick=e=>{const lens=e.target.closest("[data-lens]")?.dataset.lens;if(lens)store.set({lens})};
$("team").onchange=e=>{store.set({team:e.target.value});refreshDensity().catch(error)};
$("visual").onchange=e=>store.set({visual:e.target.value});$("layout").onchange=e=>setLayout(e.target.value);
$("overlayToggle").onclick=()=>store.set({overlay:!state.overlay});$("toggleInspector").onclick=actions.inspector;
$("collapseNav").onclick=$("navToggle").onclick=()=>store.set({sidebar:!state.sidebar});
$("clearSelection").onclick=()=>{store.set({selected:[]});refreshDensity().catch(error)};
$("focus").onclick=()=>{document.body.classList.toggle("focus-mode");requestAnimationFrame(()=>fitOverlay(video,overlay))};
$("fullscreen").onclick=safe(()=>document.fullscreenElement?document.exitFullscreen():$("videoSurface").requestFullscreen());
$("pitchIn").onclick=()=>store.set({pitchZoom:Math.min(3,state.pitchZoom*1.2)});$("pitchOut").onclick=()=>store.set({pitchZoom:Math.max(.5,state.pitchZoom/1.2)});$("pitchReset").onclick=()=>store.set({pitchZoom:1});
$("opacity").oninput=e=>store.set({opacity:Number(e.target.value)});$("intensity").oninput=e=>store.set({density:Number(e.target.value)});
$("refreshDensity").onclick=safe(refreshDensity);$("timelineIn").onclick=()=>timeline.changeZoom(2);$("timelineOut").onclick=()=>timeline.changeZoom(.5);$("timelineFit").onclick=()=>{timeline.zoom=1;timeline.start=0;timeline.draw()};
$("clearRange").onclick=()=>setRange(null);$("rangeSelect").onchange=e=>store.set({rangeMode:e.target.checked});
$("editRange").onclick=safe(async()=>{if(!overview)return;const fps=overview.metadata.fps,[a,b]=state.interval||[0,overview.metadata.frame_count-1],v=await editor("Set source interval (seconds)",[["start","Start seconds","number"],["end","End seconds","number"]],{start:(a/fps).toFixed(3),end:(b/fps).toFixed(3)});if(v){if(!v.start.trim()||!v.end.trim()||!Number.isFinite(+v.start)||!Number.isFinite(+v.end)||+v.start>+v.end)throw Error("Enter a valid increasing time interval");setRange([+v.start*fps,+v.end*fps])}});
$("bookmark").onclick=safe(saveMoment);$("saveClip").onclick=safe(saveClip);
$("undo").onclick=()=>{try{notes.undo()}catch(e){error(e)}draw()};$("redo").onclick=()=>{try{notes.redoOne()}catch(e){error(e)}draw()};
$("deleteAnnotation").onclick=()=>{if(state.annotationId){notes.remove(state.annotationId);store.set({annotationId:null})}};
$("tool").onchange=e=>store.set({tool:e.target.value});$("ink").oninput=e=>store.set({ink:e.target.value});
$("exportData").onclick=()=>goto("exports");

function localPoint(e,canvas){const r=canvas.getBoundingClientRect();return{x:(e.clientX-r.left)/r.width*canvas.width,y:(e.clientY-r.top)/r.height*canvas.height}}
function annotationPoint(p,target){return target==="pitch"?pitch.inverse(p.x,p.y,geometry(overview.metadata),state.pitchZoom):p}
for(const[target,canvas]of [["video",overlay],["pitch",$("pitch")]]){
  canvas.onpointerdown=e=>{
    if(!overview||!current)return;const p=localPoint(e,canvas);
    if(state.tool==="annotation"){
      const transform=target==="video"?p=>p:p=>{const[x,y]=pitch.point(p,geometry(overview.metadata),state.pitchZoom);return{x,y}};
      store.set({annotationId:notes.hit(p.x,p.y,state.frame,target,transform)});return;
    }
    if(state.tool!=="select"){
      if($("drawTarget").value!==target){toast("Choose "+target+" as the drawing surface");return}
      pause();const a=annotationPoint(p,target);drawn={target,x:a.x,y:a.y,frame:state.frame,tool:state.tool,ink:state.ink,range:state.interval?[...state.interval]:null};canvas.setPointerCapture(e.pointerId);return;
    }
    if(target==="pitch"){
      if(state.lens==="motion"){
        const path=pitch.paths.map(q=>({...q,d:Math.hypot(q.x-p.x,q.y-p.y)})).sort((a,b)=>a.d-b.d)[0];
        if(path?.d<10){seek(path.frame).catch(error);return}
      }
      const hit=pitch.targets.map(q=>({...q,d:Math.hypot(q.x-p.x,q.y-p.y)})).sort((a,b)=>a.d-b.d)[0];
      if(hit?.d<20)select(hit.id,e.shiftKey);
    }else{
      const candidates=current.players.filter(q=>(!state.team||q.team===state.team)&&q.box&&p.x>=q.box[0]&&p.x<=q.box[2]&&p.y>=q.box[1]&&p.y<=q.box[3]);
      candidates.sort((a,b)=>Math.hypot(p.x-a.contact.x,p.y-a.contact.y)-Math.hypot(p.x-b.contact.x,p.y-b.contact.y));
      if(candidates[0])select(candidates[0].original_track_id,e.shiftKey);
    }
  };
  canvas.onpointermove=e=>{if(!drawn||drawn.target!==target)return;const p=annotationPoint(localPoint(e,canvas),target);draw();const g=geometry(overview.metadata),transform=target==="video"?p=>p:p=>{const[x,y]=pitch.point(p,g,state.pitchZoom);return{x,y}};const preview=new AnalystNotes();preview.drawings=[{...drawn,id:"preview",u:p.x,v:p.y}];preview.render(canvas.getContext("2d"),state.frame,target,transform)};
  canvas.onpointerup=safe(async e=>{if(!drawn||drawn.target!==target)return;const d=drawn;drawn=null;const p=annotationPoint(localPoint(e,canvas),target);if(d.tool==="text"){const value=await editor("Annotation text",[["text","Text"]]);if(!value?.text)return;d.text=value.text.slice(0,300)}notes.add({...d,u:p.x,v:p.y});draw()});
  canvas.onpointercancel=()=>{drawn=null};
}
$("playerSearch").oninput=e=>{
  const q=e.target.value.trim().replace(/^#/,"");const matches=overview?.tracks.filter(t=>t.id!=null&&String(t.id).includes(q)).slice(0,20)||[];
  $("playerResults").replaceChildren(...(q?matches:[]).map(t=>{const b=document.createElement("button");b.textContent="#"+t.id+" · "+dominant(t.team_counts);b.onclick=()=>{select(t.id);e.target.value="";$("playerResults").replaceChildren()};return b}));
};
const commands=()=>[...workspaces.map(([page,,title])=>({title,run:()=>goto(page)})),{title:"Play / pause",run:safe(togglePlay)},{title:"Save moment",run:safe(saveMoment)},{title:"Save interval as clip",run:safe(saveClip)},{title:"Export analyst notes",run:()=>notes.export()}];
function commandResults(){const query=$("commandSearch").value.toLowerCase();$("commandResults").replaceChildren(...commands().filter(c=>c.title.toLowerCase().includes(query)).map(c=>{const b=document.createElement("button");b.textContent=c.title;b.onclick=()=>{$("palette").close();c.run()};return b}))}
$("command").onclick=()=>{$("commandSearch").value="";commandResults();$("palette").showModal();$("commandSearch").focus()};$("commandSearch").oninput=commandResults;
document.querySelectorAll("[data-close]").forEach(b=>b.onclick=()=>b.closest("dialog").close());
document.addEventListener("keydown",e=>{
  if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==="k"){e.preventDefault();if(!document.querySelector("dialog[open]"))$("command").click();return}
  if(["INPUT","TEXTAREA","SELECT"].includes(e.target.tagName)||document.querySelector("dialog[open]"))return;
  if((e.ctrlKey||e.metaKey)&&e.key.toLowerCase()==="z"){e.preventDefault();$(e.shiftKey?"redo":"undo").click();return}
  if(state.page!=="studio")return;
  if(e.code==="Space"){e.preventDefault();togglePlay().catch(error)}
  if(e.key==="ArrowLeft"||e.key==="ArrowRight"){e.preventDefault();seek(state.frame+(e.key==="ArrowRight"?1:-1)).catch(error)}
  if(e.key.toLowerCase()==="f")$("focus").click();
  if(e.key==="Escape")store.set({selected:[],annotationId:null});
});
new ResizeObserver(()=>fitOverlay(video,overlay)).observe($("videoSurface"));
document.addEventListener("fullscreenchange",()=>fitOverlay(video,overlay));

connectClips($,async id=>{goto("studio");await openMatch(id)});

// Always suppress reviewed paint and previous browser marks on the video overlay.
function paintKey(){
  return "chaal.paint."+state.match+"."+current.frame+"."+current.ball.point.join(",");
}
$("logout").onclick=async()=>{
  const response=await fetch("/auth/logout",{method:"POST",headers:{"Content-Type":"application/json"},body:"{}"});
  if(response.ok)location.replace("/");
  else $("status").textContent="Could not log out. Please retry.";
};
window.addEventListener("pageshow",async event=>{
  if(event.persisted&&!(await (await fetch("/auth/session")).json()).active)location.replace("/login");
});

window.studioV2={state,store,data,notes,seek,select,goto,setRange,refreshDensity,get current(){return current},get overview(){return overview},get density(){return density},get presented(){return presented},get renderTimes(){return drawTimes}};
try{const matches=await data.request("/api/matches");$("match").replaceChildren(...matches.map(m=>new Option(m.title||m.analysis_id.replaceAll("_"," "),m.analysis_id)));if(matches.length){
  const entry=new URLSearchParams(location.search);
  const requested=entry.get("match")||initialUstad;
  if(matches.some(m=>m.analysis_id===requested))$("match").value=requested;
  await openMatch($("match").value);
  const entryFrame=Number(entry.get("frame"));
  if(entry.has("frame")&&Number.isInteger(entryFrame)&&entryFrame>=0)await seek(Math.min(entryFrame,overview.metadata.frame_count-1));
}else $("status").textContent="No compatible saved analyses found"}catch(e){error(e)}

// Return to the unified product home with the current source selection.
$("openChaal").onclick=()=>{video.pause();$("openChaal").href="/app/?"+new URLSearchParams({section:"projects",match:state.match||"",frame:current?.frame??state.frame??0});};
