const $=id=>document.getElementById(id), video=$("video");
const state={match:null,frame:0,selected:null,team:"",lens:"structure",preset:"Clean",from:0,to:0,playing:false,drawings:[],redo:[],bookmarks:[]};
const cache=new Map(),pending=new Map();let metadata,epoch=0,current=null,presented=0,drag=null,renderTimes=[];
function persist(){try{localStorage.setItem("studio:"+state.match,JSON.stringify({drawings:state.drawings,bookmarks:state.bookmarks}))}catch{$("status").textContent="Local notes storage unavailable"}}
function restore(){try{const saved=JSON.parse(localStorage.getItem("studio:"+state.match)||"{}");state.drawings=saved.drawings||[];state.bookmarks=saved.bookmarks||[]}catch{state.drawings=[];state.bookmarks=[]}}
async function page(n){const key=state.match+":"+n;if(cache.has(key))return cache.get(key);if(pending.has(key))return pending.get(key);
 const match=state.match,p=fetch("/api/frames/"+encodeURIComponent(match)+"?page="+n).then(r=>{if(!r.ok)throw Error("Frame block unavailable");return r.json()}).then(d=>{cache.set(key,d);while(cache.size>6)cache.delete(cache.keys().next().value);pending.delete(key);return d});
 pending.set(key,p);return p}
function stop(){video.pause();state.playing=false;$("play").textContent="Play"}
async function seek(frame){stop();const id=epoch;state.frame=Math.max(0,Math.min(metadata.frame_count-1,Math.round(frame)));const f=state.frame;await page(Math.floor(f/300));if(id!==epoch||f!==state.frame)return;video.currentTime=f/metadata.fps+.001}
function rows(){return(current?.players||[]).filter(p=>!state.team||p.team===state.team)}
const colour=p=>p.role==="REFEREE"?"#FBBF24":({TEAM_1:"#A78BFA",TEAM_2:"#34D399"}[p.team]||"#94A3B8");
function choose(id){state.selected=id;draw()}
function loadedFrames(){return [...cache.values()].filter(d=>d.analysis_id===state.match).flatMap(d=>d.frames).filter(f=>f.frame>=state.from&&f.frame<=state.to).sort((a,b)=>a.frame-b.frame)}
function dot(ctx,x,y,r,fill){ctx.fillStyle=fill;ctx.beginPath();ctx.arc(x,y,r,0,7);ctx.fill()}
function draw(){
 if(!current||video.readyState<2||video.seeking)return;
 const start=performance.now(),ctx=$("overlay").getContext("2d");ctx.clearRect(0,0,metadata.width,metadata.height);let occupied=[];
 for(const p of rows()){if(!p.contact)continue;const{x,y}=p.contact,[a,b,c,d]=p.box;const r=Math.max(9,Math.min(28,(d-b)*.26));
  ctx.strokeStyle=colour(p);ctx.lineWidth=3;const uncertain=p.quality.overlap>=.35||p.confidence.detection<.3;ctx.setLineDash(uncertain?[7,5]:[]);
  if(state.preset==="Diagnostics")ctx.strokeRect(a,b,c-a,d-b);
  else for(const angle of [.1,1.1]){ctx.beginPath();ctx.ellipse(x,y,r,r*.29,0,angle*Math.PI,(angle+.8)*Math.PI);ctx.stroke()}
  ctx.setLineDash([]);if(p.original_track_id===state.selected){ctx.strokeStyle="white";ctx.beginPath();ctx.ellipse(x,y,r+5,r*.29+4,0,0,7);ctx.stroke()}
  const label=String(p.original_track_id??"?")+(uncertain?" ?":""),w=20+label.length*17;
  let slot=null;for(const offset of [0,35,70]){const rect=[Math.min(metadata.width-w-2,x+r+4),Math.min(metadata.height-34,y+offset),w,32];if(occupied.every(q=>rect[0]+w<q[0]||rect[0]>q[0]+q[2]||Math.abs(rect[1]-q[1])>33)){slot=rect;break}}
  if(slot){occupied.push(slot);ctx.fillStyle="#10121be0";ctx.beginPath();ctx.roundRect(...slot,6);ctx.fill();ctx.fillStyle=colour(p);ctx.font="bold 24px Segoe UI";ctx.fillText(label,slot[0]+7,slot[1]+25)}
 }
 if(current.ball){const[x,y]=current.ball.point;ctx.fillStyle="white";ctx.strokeStyle="#09090f";ctx.beginPath();ctx.moveTo(x-8,y-25);ctx.lineTo(x+8,y-25);ctx.lineTo(x,y-12);ctx.closePath();ctx.fill();ctx.stroke()}
 if(state.preset==="Analyst"&&state.selected!==null){ctx.beginPath();let old=null;for(const f of loadedFrames().filter(f=>f.frame<=current.frame&&f.frame>current.frame-25)){const p=f.players.find(p=>p.original_track_id===state.selected);if(!p?.contact){old=null;continue}const{x,y}=p.contact;if(old&&f.frame===old+1)ctx.lineTo(x,y);else ctx.moveTo(x,y);old=f.frame}ctx.strokeStyle="white";ctx.stroke()}
 for(const d of state.drawings.filter(d=>d.frame===current.frame)){ctx.strokeStyle="#FFFFFF";ctx.lineWidth=4;ctx.beginPath();if(d.tool==="circle")ctx.arc(d.x,d.y,Math.hypot(d.u-d.x,d.v-d.y),0,7);else{ctx.moveTo(d.x,d.y);ctx.lineTo(d.u,d.v);if(d.tool==="arrow"){const angle=Math.atan2(d.v-d.y,d.u-d.x);ctx.moveTo(d.u-20*Math.cos(angle-.4),d.v-20*Math.sin(angle-.4));ctx.lineTo(d.u,d.v);ctx.lineTo(d.u-20*Math.cos(angle+.4),d.v-20*Math.sin(angle+.4))}}ctx.stroke()}
 drawPitch();inspector();timeline();
 $("clock").textContent="Frame "+current.frame+" · "+current.timestamp.toFixed(3)+" s";$("scrub").value=current.frame;
 $("overlay").dataset.frame=current.frame;$("pitch").dataset.frame=current.frame;renderTimes.push(performance.now()-start);if(renderTimes.length>120)renderTimes.shift();
 $("perf").textContent="Render "+(renderTimes.reduce((a,b)=>a+b,0)/renderTimes.length).toFixed(1)+" ms · "+cache.size+" blocks";
}
const px=p=>[(p.x+52.5)*6,(p.y+34)*6];
function hull(points){const p=points.map(v=>[v.x,v.y]).sort((a,b)=>a[0]-b[0]||a[1]-b[1]),cross=(a,b,c)=>(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]);let lower=[],upper=[];for(const v of p){while(lower.length>=2&&cross(lower.at(-2),lower.at(-1),v)<=0)lower.pop();lower.push(v)}for(const v of [...p].reverse()){while(upper.length>=2&&cross(upper.at(-2),upper.at(-1),v)<=0)upper.pop();upper.push(v)}return lower.slice(0,-1).concat(upper.slice(0,-1))}
function drawPitch(){const ctx=$("pitch").getContext("2d");ctx.clearRect(0,0,630,408);ctx.strokeStyle="#647f73";ctx.lineWidth=2;ctx.strokeRect(2,2,626,404);ctx.beginPath();ctx.moveTo(315,0);ctx.lineTo(315,408);ctx.stroke();ctx.beginPath();ctx.arc(315,204,55,0,7);ctx.stroke();
 const frames=loadedFrames(),points=rows().filter(p=>p.pitch),matches=frames.flatMap(f=>f.players.filter(p=>(state.selected===null||p.original_track_id===state.selected)&&(!state.team||p.team===state.team)&&p.pitch).map(p=>({...p,frame:f.frame})));
 if(state.lens==="space"){for(const p of matches){const[x,y]=px(p.pitch);dot(ctx,x,y,6,colour(p)+"18")}}
 if(state.lens==="motion"){const grouped=new Map();for(const p of matches){let old=grouped.get(p.original_track_id);const[x,y]=px(p.pitch);if(old&&p.frame===old.frame+1){ctx.strokeStyle=colour(p)+"80";ctx.beginPath();ctx.moveTo(...old.xy);ctx.lineTo(x,y);ctx.stroke()}grouped.set(p.original_track_id,{xy:[x,y],frame:p.frame})}}
 for(const p of points){const[x,y]=px(p.pitch);dot(ctx,x,y,5,colour(p));if(p.original_track_id===state.selected){ctx.strokeStyle="white";ctx.beginPath();ctx.arc(x,y,9,0,7);ctx.stroke()}}
 const teams=[...new Set(points.filter(p=>p.role==="OUTFIELD_PLAYER").map(p=>p.team))];let text=[];
 for(const team of teams){const q=points.filter(p=>p.team===team&&p.role==="OUTFIELD_PLAYER").map(p=>p.pitch);if(q.length<3)continue;const xs=q.map(p=>p.x),ys=q.map(p=>p.y),x=xs.reduce((a,b)=>a+b)/q.length,y=ys.reduce((a,b)=>a+b)/q.length;const rms=Math.sqrt(q.reduce((s,p)=>s+(p.x-x)**2+(p.y-y)**2,0)/q.length);const polygon=hull(q),area=Math.abs(polygon.reduce((sum,p,i)=>{let next=polygon[(i+1)%polygon.length];return sum+p[0]*next[1]-next[0]*p[1]},0))/2;text.push(team+" · "+q.length+" visible\nWidth "+(Math.max(...ys)-Math.min(...ys)).toFixed(1)+" m · Depth "+(Math.max(...xs)-Math.min(...xs)).toFixed(1)+" m · RMS "+rms.toFixed(1)+" m | Hull "+area.toFixed(1)+" m2");if(state.lens==="structure"){ctx.fillStyle=colour(points.find(p=>p.team===team))+"18";ctx.strokeStyle=colour(points.find(p=>p.team===team));ctx.beginPath();polygon.forEach((p,i)=>{const[u,v]=px({x:p[0],y:p[1]});if(i)ctx.lineTo(u,v);else ctx.moveTo(u,v)});ctx.closePath();ctx.fill();ctx.stroke();const[a,b]=px({x,y});ctx.strokeStyle="white";ctx.strokeRect(a-4,b-4,8,8)}}
 $("metrics").textContent=state.lens==="vision"?current.calibration.reason+"\n"+rows().length+" current observations\nBall "+(current.ball?"saved detection, active identity unverified":"unavailable"):text.join("\n\n");$("lensTitle").textContent={structure:"Visible structure",space:"Loaded interval occupation",motion:"Loaded interval trajectories",vision:"Data quality"}[state.lens];
}
function inspector(){const list=loadedFrames(),records=list.flatMap(f=>f.players.filter(p=>p.original_track_id===state.selected));const p=current.players.find(p=>p.original_track_id===state.selected);if(state.selected===null){$("inspector").textContent="Select a tracklet in either view";return}const mapped=records.filter(p=>p.pitch);$("inspector").textContent="#"+state.selected+" · original tracklet\n"+(p?p.team+" / "+p.role:"Absent in current frame")+"\n"+records.length+" loaded observations · "+(100*mapped.length/Math.max(records.length,1)).toFixed(1)+"% mapped\n"+(p?"Detection "+(p.confidence.detection??0).toFixed(2)+" · Contact "+p.contact.source:"")+"\n"+(mapped.length?"Average "+(mapped.reduce((s,p)=>s+p.pitch.x,0)/mapped.length).toFixed(1)+", "+(mapped.reduce((s,p)=>s+p.pitch.y,0)/mapped.length).toFixed(1)+" m":"Position unavailable")}
function timeline(){const ctx=$("quality").getContext("2d");ctx.clearRect(0,0,1200,40);for(const f of loadedFrames()){const x=f.frame/metadata.frame_count*1200,w=Math.max(1,1200/metadata.frame_count);ctx.fillStyle=f.calibration.available?"#34d399":"#484454";ctx.fillRect(x,0,w,10);if(f.ball){ctx.fillStyle="#a78bfa";ctx.fillRect(x,15,w,10)}if(f.cut){ctx.fillStyle="white";ctx.fillRect(x,0,2,30)}}ctx.fillStyle="white";ctx.fillRect(state.frame/metadata.frame_count*1200,0,2,40)}
let displayRequest=0;
async function display(frame){const id=epoch,request=++displayRequest;const d=await page(Math.floor(frame/300));if(id!==epoch||request!==displayRequest)return;current=d.frames.find(f=>f.frame===frame);state.frame=frame;if(current)draw()}
video.onended=stop;
video.onseeked=()=>display(Math.min(metadata.frame_count-1,Math.floor(video.currentTime*metadata.fps)));
async function buffer(frame){const id=epoch;stop();$("status").textContent="Loading next frame block";await page(Math.floor(frame/300));if(id!==epoch)return;await new Promise(resolve=>{video.addEventListener("seeked",resolve,{once:true});video.currentTime=frame/metadata.fps+.001});if(id!==epoch)return;await video.play();state.playing=true;$("play").textContent="Pause";$("status").textContent=metadata.frame_count+" frames · saved analysis";video.requestVideoFrameCallback(tick)}
function tick(_,meta){if(video.paused)return;const f=Math.round(meta.mediaTime*metadata.fps);presented=meta.mediaTime;if($("loop").checked&&f>=state.to){video.currentTime=state.from/metadata.fps;return video.requestVideoFrameCallback(tick)}if(!cache.has(state.match+":"+Math.floor(f/300))){buffer(f).catch(e=>{$("status").textContent=e.message;stop()});return}display(f).catch(e=>{$("status").textContent=e.message;stop()});video.requestVideoFrameCallback(tick)}
$("play").onclick=async()=>{if(!video.paused)return stop();await video.play();state.playing=true;$("play").textContent="Pause";video.requestVideoFrameCallback(tick)};
$("prev").onclick=()=>seek(state.frame-1);$("next").onclick=()=>seek(state.frame+1);$("scrub").oninput=e=>seek(+e.target.value);$("speed").onchange=()=>video.playbackRate=+$("speed").value;
$("team").onchange=()=>{state.team=$("team").value;draw()};$("preset").onchange=()=>{state.preset=$("preset").value;draw()};
for(const b of document.querySelectorAll("[data-lens]"))b.onclick=()=>{state.lens=b.dataset.lens;document.querySelectorAll("[data-lens]").forEach(b=>b.classList.toggle("active",b.dataset.lens===state.lens));draw()};
$("clear").onclick=()=>choose(null);$("focus").onclick=()=>document.body.classList.toggle("focus");
$("loadRange").onclick=async()=>{state.from=Math.max(0,+$("from").value);state.to=Math.min(metadata.frame_count-1,+$("to").value);if(state.from>state.to){$("status").textContent="Interval is reversed";return}const count=Math.floor(state.to/300)-Math.floor(state.from/300)+1;if(count>6){$("status").textContent="Choose an interval spanning at most six 300-frame blocks";return}for(let n=Math.floor(state.from/300);n<=Math.floor(state.to/300);n++)await page(n);$("scope").textContent="Loaded interval only · "+loadedFrames().length+" frames";draw()};
function eventPoint(e,canvas){const b=canvas.getBoundingClientRect();return[(e.clientX-b.left)*canvas.width/b.width,(e.clientY-b.top)*canvas.height/b.height]}
$("overlay").onpointerdown=e=>{const[x,y]=eventPoint(e,$("overlay"));if($("tool").value){drag={x,y,tool:$("tool").value,frame:state.frame};e.target.setPointerCapture(e.pointerId);return}const near=rows().filter(p=>p.contact).map(p=>[Math.hypot(p.contact.x-x,p.contact.y-y),p]).sort((a,b)=>a[0]-b[0])[0];if(near&&near[0]<120)choose(near[1].original_track_id)};
$("overlay").onpointerup=e=>{if(!drag)return;const[u,v]=eventPoint(e,$("overlay"));state.drawings.push({...drag,u,v});drag=null;state.redo=[];persist();draw()};
$("pitch").onclick=e=>{const[x,y]=eventPoint(e,$("pitch"));const p=rows().filter(p=>p.pitch).map(p=>[Math.hypot(px(p.pitch)[0]-x,px(p.pitch)[1]-y),p]).sort((a,b)=>a[0]-b[0])[0];if(p&&p[0]<20)choose(p[1].original_track_id)};
$("undo").onclick=()=>{const d=state.drawings.pop();if(d)state.redo.push(d);persist();draw()};$("redo").onclick=()=>{const d=state.redo.pop();if(d)state.drawings.push(d);persist();draw()};
function moments(){$("moments").replaceChildren(...state.bookmarks.map(m=>{const b=document.createElement("button");b.textContent=m.note+" · "+m.frame;b.onclick=()=>seek(m.frame);return b}))}
$("bookmark").onclick=()=>{const note=prompt("Moment note");if(note===null)return;state.bookmarks.push({frame:state.frame,note:note.slice(0,300)});persist();moments()};
$("exportNotes").onclick=()=>{const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([JSON.stringify({schema_version:1,analysis_id:state.match,drawings:state.drawings,bookmarks:state.bookmarks})],{type:"application/json"}));a.download=state.match+"_analyst_notes.json";a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)};
async function loadMatch(){stop();epoch++;cache.clear();state.match=$("match").value;state.selected=null;current=null;metadata=JSON.parse($("match").selectedOptions[0].dataset.meta);state.from=0;state.to=metadata.frame_count-1;$("from").value=0;$("to").value=state.to;$("scrub").max=state.to;restore();moments();$("overlay").width=metadata.width;$("overlay").height=metadata.height;$("csv").href="/export/"+state.match+"/player_positions.csv";$("summary").href="/export/"+state.match+"/summary.json";$("status").textContent=metadata.frame_count+" frames · saved analysis";video.onloadedmetadata=()=>seek(0);video.src="/media/"+state.match;await page(0)}
$("match").onchange=loadMatch;
document.addEventListener("keydown",e=>{if(["INPUT","SELECT","TEXTAREA"].includes(e.target.tagName))return;if(e.code==="Space"){e.preventDefault();$("play").click()}if(e.key==="ArrowRight")seek(state.frame+1);if(e.key==="ArrowLeft")seek(state.frame-1);if(e.key==="Escape")choose(null)});
const matches=await fetch("/api/matches").then(r=>r.json());for(const m of matches){const o=new Option(m.analysis_id,m.analysis_id);o.dataset.meta=JSON.stringify(m.metadata);$("match").append(o)}if(matches.length)await loadMatch();else $("status").textContent="No compatible saved analyses found";
window.studio={state,seek,page,loadedFrames,select:choose,get current(){return current},get renderTimes(){return renderTimes},get presented(){return presented}};

// Upload inspection is independent of match playback and never submits analysis jobs.
let inspecting=false;
$("inspectUpload").onclick=()=>{
 if(inspecting)return;
 const file=$("uploadFile").files[0],output=$("uploadResult"),status=$("uploadState"),progress=$("uploadProgress");
 output.textContent="";
 if(!file){status.textContent="Select a local video to inspect.";return}
 if(!file.size){status.textContent="The selected file is empty.";return}
 if(file.size>2*1024**3){status.textContent="The file exceeds the 2 GiB upload limit.";return}
 const sport=$("uploadSport").value;
 if(!["football","futsal"].includes(sport))return;
 inspecting=true;$("inspectUpload").disabled=true;progress.hidden=false;progress.value=0;
 status.textContent="Uploading "+file.name;
 const xhr=new XMLHttpRequest();xhr.open("POST","/api/uploads?sport="+sport);
 xhr.setRequestHeader("Content-Type","application/octet-stream");xhr.setRequestHeader("X-File-Name",encodeURIComponent(file.name));
 xhr.upload.onprogress=e=>{if(e.lengthComputable){progress.max=e.total;progress.value=e.loaded;status.textContent=e.loaded.toLocaleString()+" / "+e.total.toLocaleString()+" bytes sent"}};
 xhr.upload.onload=()=>{progress.removeAttribute("value");status.textContent="Inspecting uploaded footage..."};
 const finish=()=>{inspecting=false;$("inspectUpload").disabled=false;progress.hidden=true};
 xhr.onload=()=>{
  finish();let response;
  try{response=JSON.parse(xhr.responseText)}catch{status.textContent="The inspection service returned an unreadable response.";return}
  if(xhr.status!==201){status.textContent=typeof response.error==="string"?response.error:"Inspection failed (HTTP "+xhr.status+").";return}
  const preflight=response.preflight,meta=preflight?.metadata;
  if(!meta||typeof preflight.can_attempt!=="boolean"){status.textContent="Inspection response is missing required metadata.";return}
  const lines=[response.filename+" / "+response.sport,"Upload ID "+response.upload_id,
   meta.width+" x "+meta.height+" pixels / "+meta.fps+" nominal fps / "+meta.frame_count+" frames",
   Number(preflight.duration_nominal_seconds).toFixed(2)+" nominal seconds",
   preflight.can_attempt?"Sampled decoding passed. Football analysis suitability remains unverified.":"Sampled decoding did not pass. Review the inspection warnings."];
  for(const warning of preflight.warnings||[])lines.push("Warning - "+warning);
  for(const limit of preflight.limits||[])lines.push("Limit - "+limit);
  lines.push("Analysis-job submission is not available yet. Saved match playback remains available.");
  output.textContent=lines.join("\n");status.textContent="Inspection complete. No analysis job was started.";
 };
 xhr.onerror=()=>{finish();status.textContent="Upload connection failed. Keep the original file and retry when the local service is available."};
 xhr.onabort=()=>{finish();status.textContent="Upload stopped. No analysis job was started."};
 xhr.send(file);
};
