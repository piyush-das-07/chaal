const $=id=>document.getElementById(id), video=$("video"), overlay=$("overlay"), pitch=$("pitch");
const palette={TEAM_1:"#a78bfa",TEAM_2:"#34d399"};
const layerNames={markers:"Foot markers",ids:"Track IDs",names:"Names / numbers",confidence:"Team confidence",boxes:"Bounding boxes",trails:"Recent paths",arrows:"Movement direction",hulls:"Observed hulls",centroids:"Centroids",dimensions:"Width / depth",lines:"Tactical lines",neighbours:"Nearby teammates",zones:"Zones / half-spaces",dominance:"Proximity regions",overloads:"Local overloads",free:"Unoccupied cells",corridors:"Estimated corridors",averages:"Average positions",heat:"Interval heatmap",manual:"Manual groups"};
const layerState=new Set(["markers","ids"]);
let meta, key, bundle, report, current=0, generation=0, pending, revision=0, targets=[], recent=[], lastDecoded=null;
const geometryLayers=new Set(["hulls","centroids","dimensions","lines","neighbours","zones","manual"]);
const spatialLayers=new Set(["dominance","overloads","free"]);
let pitchBackground=null,pitchBackgroundKey="",announcedMatch=null;
function refreshLayers(){
  if(bundle&&([...layerState].some(id=>geometryLayers.has(id)&&!bundle.paths[id])||
     [...layerState].some(id=>spatialLayers.has(id))&&!bundle.metrics.spatial)){
    bundle=null;synchronize(current);
  }else draw();
}
for(const [id,name] of Object.entries(layerNames)){
  const label=document.createElement("label"), input=document.createElement("input");
  input.type="checkbox";input.checked=layerState.has(id);input.id="layer-"+id;
  input.onchange=()=>{input.checked?layerState.add(id):layerState.delete(id);refreshLayers()};
  label.append(input,document.createTextNode(name));$("layers").append(label);
}
const chosen=p=>(!$("team").value||p.team===$("team").value);
const fmt=x=>x==null?"Unavailable":typeof x==="number"?x.toFixed(1):String(x);
function table(rows){
  const t=document.createElement("table");
  for(const [label,value] of rows){const r=t.insertRow();r.insertCell().textContent=label;r.insertCell().textContent=fmt(value)}
  return t;
}
async function request(url,signal){const r=await fetch(url,{signal});const d=await r.json();if(!r.ok)throw Error(d.error||r.status);return d}
function query(extra={}){return new URLSearchParams({match:key,direction:$("direction").value,
  spatial:[...layerState].some(id=>spatialLayers.has(id))?"1":"0",
  layers:[...layerState].filter(id=>geometryLayers.has(id)).join(","),...extra})}
function clear(){
  bundle=null;
  overlay.getContext("2d").clearRect(0,0,overlay.width,overlay.height);
  pitch.getContext("2d").clearRect(0,0,pitch.width,pitch.height);
  overlay.dataset.frame=pitch.dataset.frame="";
}
async function synchronize(index){
  if(!meta)return;
  index=Math.max(0,Math.min(meta.frame_count-1,index));
  if(current===index&&bundle)return;
  current=index;const token=++generation;
  pending?.abort();pending=new AbortController();clear();
  $("seek").value=index;$("clock").textContent="Frame "+index+" / "+(index/meta.fps).toFixed(3)+" s";
  try{
    const data=await request("./api/frame?"+query({frame:index}),pending.signal);
    if(token!==generation||current!==index||video.seeking)return;
    bundle=data;
    if(announcedMatch!==key){announcedMatch=key;window.dispatchEvent(new Event("chaal:navigation"));}
    if(data.source.cut)recent=[];
    if(recent.length&&index!==recent.at(-1).frame&&index!==recent.at(-1).frame+1)recent=[];
    if(!recent.length||index!==recent.at(-1).frame)recent.push({frame:index,source:data.source});recent=recent.slice(-30);
    const old=$("player").value;
    const ids=[...new Set(data.source.players.filter(chosen).map(p=>p.track_id).filter(x=>x!=null))];
    $("player").replaceChildren(new Option("All visible players",""),...ids.map(id=>new Option("Track "+id,id)));
    if(ids.map(String).includes(old))$("player").value=old;
    const corrections=data.source.players.filter(p=>p.team_correction).length;
    $("quality").textContent=data.source.calibration.reason+" · "+data.metrics.accepted_players+"/"+data.metrics.observed_players+" accepted mapped observations · "+data.geometry.sport+(corrections?" · "+corrections+" experimental team correction(s)":"")+" · Ball events and physical performance unavailable";
    draw();stats();refreshLayers();
  }catch(e){if(e.name!=="AbortError")$("quality").textContent=e.message}
}
function decoded(time){
  if(!meta)return;
  lastDecoded=Math.max(0,Math.min(meta.frame_count-1,Math.floor(time*meta.fps+1e-4)));
  synchronize(lastDecoded);
}
if(video.requestVideoFrameCallback){
  const loop=(_,m)=>{decoded(m.mediaTime);video.requestVideoFrameCallback(loop)};
  video.requestVideoFrameCallback(loop);
}else{
  $("quality").textContent="This browser lacks decoded-frame callbacks. Playback overlays are unavailable.";
  video.ontimeupdate=()=>{if(video.paused&&!video.seeking)decoded(video.currentTime)};
}
video.onseeking=()=>{++generation;pending?.abort();clear();recent=[]};
video.onseeked=()=>{
  const index=Math.max(0,Math.min(meta.frame_count-1,Math.floor(video.currentTime*meta.fps+1e-4)));
  if(video.requestVideoFrameCallback){if(lastDecoded===index)synchronize(index)}
  else decoded(video.currentTime);
};
function seek(i){video.pause();$("play").textContent="Play";recent=[];video.currentTime=(Math.max(0,Math.min(meta.frame_count-1,i))+.1)/meta.fps}
$("seek").oninput=()=>seek(Number($("seek").value));
$("prev").onclick=()=>seek(current-1);$("next").onclick=()=>seek(current+1);
$("play").onclick=async()=>{if(video.paused){await video.play();$("play").textContent="Pause"}else{video.pause();$("play").textContent="Play"}};
video.onended=()=>{$("play").textContent="Play"};
$("fullscreen").onclick=()=>{$("panels").requestFullscreen?.().catch(e=>$("quality").textContent=e.message)};
$("speed").onchange=()=>{video.playbackRate=Number($("speed").value)};
function pitchPoint([x,y]){
  const g=bundle.geometry,s=Math.min((pitch.width-70)/g.length,(pitch.height-70)/g.width);
  return [pitch.width/2+x*s,pitch.height/2+y*s];
}
function project([x,y]){
  const h=bundle.source.calibration.inverse;
  if(!h)return null;
  const w=h[2][0]*x+h[2][1]*y+h[2][2];
  if(Math.abs(w)<1e-8)return null;
  const p=[(h[0][0]*x+h[0][1]*y+h[0][2])/w,(h[1][0]*x+h[1][1]*y+h[1][2])/w];
  return p.every(Number.isFinite)&&p.every(v=>Math.abs(v)<1e6)?p:null;
}
function path(ctx,points,transform,color,close=false,fill=false,label=""){
  if(transform===project){
    const h=bundle.source.calibration.inverse;
    if(!h)return;
    const w=points.map(([x,y])=>h[2][0]*x+h[2][1]*y+h[2][2]);
    if(w.some(v=>Math.abs(v)<1e-8||Math.sign(v)!==Math.sign(w[0])))return;
  }
  const values=points.map(transform);if(values.some(p=>!p))return;
  ctx.beginPath();values.forEach(([x,y],i)=>i?ctx.lineTo(x,y):ctx.moveTo(x,y));if(close)ctx.closePath();
  ctx.strokeStyle=color;ctx.lineWidth=Number($("thickness").value);if(fill){ctx.fillStyle=color+Math.round(Number($("opacity").value)*255).toString(16).padStart(2,"0");ctx.fill()}ctx.stroke();
  if(label){ctx.fillStyle=color;ctx.font="14px Segoe UI";ctx.fillText(label,values[0][0]+5,values[0][1]-5)}
}
function spatial(ctx,transform){
  const s=bundle.metrics.spatial;if(!s?.available)return;
  const g=bundle.geometry;
  for(let i=0;i<s.owners.length;i++){
    const x=i%s.columns,y=Math.floor(i/s.columns),owner=s.owners[i];
    if($("team").value&&owner!==($("team").value==="TEAM_1"?1:2))continue;
    let colour=null;
    if(layerState.has("dominance"))colour=owner===1?palette.TEAM_1:owner===2?palette.TEAM_2:"#999999";
    if(layerState.has("overloads")&&Math.abs(s.local_advantage_10m[i])>=2)colour=s.local_advantage_10m[i]>0?palette.TEAM_1:palette.TEAM_2;
    if(layerState.has("free")&&s.nearest_distance_metres[i]>10)colour="#fbbf24";
    if(!colour)continue;
    const a=x/s.columns*g.length-g.length/2,b=y/s.rows*g.width-g.width/2;
    path(ctx,[[a,b],[a+g.length/s.columns,b],[a+g.length/s.columns,b+g.width/s.rows],[a,b+g.width/s.rows]],transform,colour,true,true);
  }
}
function draw(){
  if(!bundle)return;
  const g=bundle.geometry,ctx=pitch.getContext("2d"),v=overlay.getContext("2d"), mode=$("view").value;
  $("videoPanel").hidden=mode==="pitch";$("pitchPanel").hidden=["original","tracking","broadcast"].includes(mode);
  $("panels").className=$("videoPanel").hidden||$("pitchPanel").hidden?"single":"";
  ctx.clearRect(0,0,pitch.width,pitch.height);ctx.fillStyle="#10211c";ctx.fillRect(0,0,pitch.width,pitch.height);
  v.clearRect(0,0,overlay.width,overlay.height);
  const videoLayers=!["original","cleanboth","pitch"].includes(mode);
  const projected=videoLayers&&mode!=="tracking"&&bundle.source.calibration.projection_available;
  if(layerState.has("heat")&&report)drawDensity(ctx,pitchPoint);
  if([...layerState].some(x=>["dominance","overloads","free"].includes(x))){spatial(ctx,pitchPoint);if(projected)spatial(v,project)}
  const backgroundKey=JSON.stringify([g.length,g.width,g.layout.lines]);
  if(backgroundKey!==pitchBackgroundKey){
    pitchBackground=document.createElement("canvas");pitchBackground.width=pitch.width;pitchBackground.height=pitch.height;
    for(const line of g.layout.lines)path(pitchBackground.getContext("2d"),line,pitchPoint,"#648476");
    pitchBackgroundKey=backgroundKey;
  }
  ctx.drawImage(pitchBackground,0,0);
  for(const [layer,paths] of Object.entries(bundle.paths)){
    if(!layerState.has(layer))continue;
    for(const p of paths){
      if(p.team&&$("team").value&&p.team!==$("team").value)continue;
      const colour=palette[p.team]||"#9b99b2";
      path(ctx,p.points,pitchPoint,colour,p.closed,p.fill,p.label);
      if(projected)path(v,p.points,project,colour,p.closed,p.fill,p.label);
    }
  }
  targets=[];
  for(const p of bundle.source.players.filter(chosen)){
    const selected=String(p.track_id)===$("player").value, colour=palette[p.team]||"#aaaaaa";
    const mapped=bundle.metrics.individuals.find(q=>q.track_id===p.track_id);
    if(mapped){
      const [x,y]=pitchPoint([mapped.x,mapped.y]);targets.push({x,y,id:p.track_id});
      ctx.fillStyle=colour;ctx.beginPath();ctx.arc(x,y,selected?11:7,0,7);ctx.fill();
      if(layerState.has("ids")){ctx.fillStyle="#ffffff";ctx.font="15px Segoe UI";ctx.fillText(p.track_id,x+10,y-8)}
    }
    if(!p.foot||!videoLayers)continue;
    const [x,y]=p.foot;
    v.strokeStyle=colour;v.fillStyle=colour;v.lineWidth=selected?4:2;v.font="18px Segoe UI";
    if(layerState.has("markers")||selected){v.beginPath();v.ellipse(x,y,selected?23:16,6,0,0,7);v.stroke()}
    if(layerState.has("ids"))v.fillText(p.track_id,x+18,y-9);
    if(layerState.has("names")&&(p.name||p.shirt_number!=null))v.fillText([p.name,p.shirt_number].filter(x=>x!=null).join(" "),x+18,y-28);
    if(layerState.has("confidence"))v.fillText(p.team_confidence==null?"Team confidence unavailable":fmt(p.team_confidence),x+18,y+24);
    if(layerState.has("boxes")&&p.box)v.strokeRect(p.box[0],p.box[1],p.box[2]-p.box[0],p.box[3]-p.box[1]);
    if(layerState.has("trails")||layerState.has("arrows")){
      const sequence=[];
      for(const f of recent){
        const old=f.source.players.find(q=>q.track_id===p.track_id&&q.shot===p.shot&&q.team===p.team);
        if(!old?.foot){sequence.length=0;continue}sequence.push(old);
      }
      if(sequence.length>1){
        if(layerState.has("trails"))path(v,sequence.map(q=>q.foot),p=>p,colour);
        const prev=sequence.at(-2).foot;
        if(layerState.has("arrows")&&Math.hypot(x-prev[0],y-prev[1])>1){
          const angle=Math.atan2(y-prev[1],x-prev[0]);
          path(v,[[x,y],[x+25*Math.cos(angle),y+25*Math.sin(angle)]],p=>p,colour,false,false,"image motion");
        }
        const metricPoints=sequence.filter(q=>q.calibration_reliable&&q.pitch_x!=null&&q.pitch_y!=null).map(q=>[q.pitch_x,q.pitch_y]);
        if(layerState.has("trails")&&metricPoints.length>1)path(ctx,metricPoints,pitchPoint,colour);
      }
    }
  }
  if(layerState.has("averages")&&report){
    for(const track of report.tracks.filter(chosen)){const [x,y]=pitchPoint(track.average_position);ctx.strokeStyle=palette[track.team];ctx.strokeRect(x-9,y-9,18,18)}
  }
  const selected=bundle.metrics.individuals.find(p=>String(p.track_id)===$("player").value);
  if(layerState.has("corridors")&&selected){
    const near=bundle.metrics.individuals.filter(p=>p.team===selected.team&&p!==selected).sort((a,b)=>Math.hypot(a.x-selected.x,a.y-selected.y)-Math.hypot(b.x-selected.x,b.y-selected.y)).slice(0,2);
    for(const p of near){const pts=[[selected.x,selected.y],[p.x,p.y]];path(ctx,pts,pitchPoint,"#fbbf24",false,false,"hypothetical lane");if(projected)path(v,pts,project,"#fbbf24",false,false,"hypothetical lane")}
  }
  overlay.dataset.frame=pitch.dataset.frame=bundle.source.frame;
  $("pitchTime").textContent=$("videoTime").textContent="Frame "+current+" · "+bundle.source.timestamp.toFixed(3)+"s";
}
function stats(){
  if(!bundle)return;
  $("teamStats").replaceChildren();
  for(const [team,s] of Object.entries(bundle.metrics.teams)){
    if($("team").value&&$("team").value!==team)continue;
    $("teamStats").append(table([["Team",team],["Visible accepted / expected outfield",s.visible_players+" / "+s.expected_outfield],
      ["Width (m)",s.width_metres],["Depth (m)",s.depth_metres],["Observed hull (m²)",s.convex_hull_area_square_metres],
      ["RMS radius (m)",s.rms_radius_metres],["Mean player spacing (m)",s.average_pair_distance_metres],
      ["Formation candidate",s.formation.candidate||s.formation.reason]]));
  }
  const p=bundle.metrics.individuals.find(p=>String(p.track_id)===$("player").value);
  $("personStats").replaceChildren();
  if(p){
    const source=bundle.source.players.find(q=>q.track_id===p.track_id);
    $("personStats").append(table([["Tracklet",p.track_id],["Team",p.team],["Team evidence",source.manual_correction?"Human frame correction":source.team_correction?"Experimental local palette correction":"Saved classification"],["Original team",source.team_before_correction],["Nearest teammate (m)",p.nearest_teammate_metres],["Nearest opponent (m)",p.nearest_opponent_metres],["Centroid distance (m)",p.centroid_distance_metres],["Zone",p.zone]]));
  }
  else $("personStats").textContent="Select a mapped player. Team and identity estimates remain unverified.";
}
pitch.onclick=e=>{const r=pitch.getBoundingClientRect(),x=(e.clientX-r.left)*pitch.width/r.width,y=(e.clientY-r.top)*pitch.height/r.height;
  const p=targets.find(p=>Math.hypot(p.x-x,p.y-y)<18);if(p){$("player").value=p.id;draw();stats()}};
overlay.onclick=e=>{if(!bundle)return;const r=overlay.getBoundingClientRect(),x=(e.clientX-r.left)*overlay.width/r.width,y=(e.clientY-r.top)*overlay.height/r.height;const p=bundle.source.players.filter(chosen).find(p=>p.box&&x>=p.box[0]&&x<=p.box[2]&&y>=p.box[1]&&y<=p.box[3]);if(p){$("player").value=p.track_id;draw();stats()}};
function intervalQuery(){return query({start:$("start").value,end:$("end").value,team:$("team").value,players:$("player").value,sigma:$("sigma").value})}
async function analyze(){
  const token=++revision;const button=$("analyze");button.disabled=true;$("rangeState").textContent="Calculating saved observations";
  try{
    const result=await request("./api/interval?"+intervalQuery());if(token!==revision)return;
    report=result;$("rangeState").textContent=result.frame_count+" frames · "+result.heatmap.player_seconds.toFixed(2)+" accepted player-seconds · normalized occupancy";
    $("summary").replaceChildren();
    for(const [team,s] of Object.entries(result.teams))$("summary").append(table([["Team",team],["Usable frames",s.available_frames],...Object.entries(s.means)]));
    const filtered=result.tracks.filter(p=>!$("player").value||String(p.track_id)===$("player").value);
    $("summary").append(document.createTextNode(filtered.length+" shot/team-scoped tracklets. No cross-shot identity or physical-performance claim."));
    drawDensity($("heat").getContext("2d"),([x,y])=>[(x/bundle.geometry.length+.5)*840,(y/bundle.geometry.width+.5)*560],true);draw();
  }catch(e){$("rangeState").textContent=e.message}finally{if(token===revision)button.disabled=false}
}
function drawDensity(ctx,transform,clear=false){
  if(!report||!bundle)return;if(clear){ctx.clearRect(0,0,840,560);ctx.fillStyle="#10211c";ctx.fillRect(0,0,840,560)}
  const heat=report.heatmap,g=bundle.geometry,max=Math.max(...heat.probability)||1;
  for(let i=0;i<heat.probability.length;i++){
    const v=heat.probability[i]/max;if(v<.01)continue;
    const x=i%heat.columns,y=Math.floor(i/heat.columns);
    const a=transform([(x/heat.columns-.5)*g.length,(y/heat.rows-.5)*g.width]),b=transform([((x+1)/heat.columns-.5)*g.length,((y+1)/heat.rows-.5)*g.width]);
    ctx.fillStyle="rgba(167,139,250,"+v*.85+")";ctx.fillRect(a[0],a[1],b[0]-a[0]+1,b[1]-a[1]+1);
  }
}
function invalidateReport(){
  ++revision;report=null;$("analyze").disabled=false;
  $("heat").getContext("2d").clearRect(0,0,840,560);
  $("summary").textContent="Analyze this interval to update the summary.";
  $("rangeState").textContent="Interval or filters changed. Analyze to update the heatmap.";
}
$("analyze").onclick=analyze;
$("view").onchange=()=>{draw();stats()};
$("opacity").oninput=draw;$("thickness").oninput=()=>{pitchBackgroundKey="";draw()};
for(const id of ["team","player"])$(id).onchange=()=>{invalidateReport();draw();stats()};
for(const id of ["start","end","sigma"])$(id).onchange=invalidateReport;
$("direction").onchange=()=>{invalidateReport();bundle=null;recent=[];synchronize(current)};
$("preset").onchange=()=>{
  const presets={"Team structure":["markers","hulls","centroids","dimensions"],"Player movement":["markers","trails","arrows","ids"],"Spatial proximity":["markers","dominance","neighbours"],"Calibration diagnostics":["markers","ids","boxes"],"Clean broadcast":["markers"],"Player tracking":["markers","ids","boxes"],"Defensive structure":["markers","lines","zones"],"Attacking structure":["markers","lines","corridors"],"Team compactness":["markers","hulls","centroids","dimensions"],"Formation analysis":["markers","lines","ids"],"Spatial dominance":["markers","dominance"],"Numerical overloads":["markers","overloads"],"Individual player":["markers","trails","arrows","ids"],"Full tactical analysis":["markers","ids","hulls","lines","dimensions","centroids"]};
  layerState.clear();for(const layer of presets[$("preset").value])layerState.add(layer);
  for(const layer of Object.keys(layerNames))$("layer-"+layer).checked=layerState.has(layer);refreshLayers();
};
function downloadCanvas(id,name){const a=document.createElement("a");a.href=$(id).toDataURL("image/png");a.download=name;a.click()}
$("heatExport").onclick=()=>{if(report)downloadCanvas("heat","heatmap.png")};$("snapshot").onclick=()=>downloadCanvas("pitch","pitch.png");
$("json").onclick=()=>{location.href="./export.json?"+intervalQuery()};
$("csv").onclick=()=>{location.href="./export.csv?"+intervalQuery()};
$("teamsCsv").onclick=()=>{location.href="./export.csv?"+intervalQuery()+"&table=team_frames"};
async function open(){
  invalidateReport();++generation;pending?.abort();video.pause();clear();recent=[];lastDecoded=null;
  $("player").replaceChildren(new Option("All visible players",""));
  $("teamStats").replaceChildren();$("personStats").textContent="Select a mapped player.";
  key=$("match").value;
  const details=window.chaalProjectInfo?.find(p=>p.analysis_id===key);
  palette.TEAM_1=details?.colour_a||"#a78bfa";palette.TEAM_2=details?.colour_b||"#34d399";
  $("team").options[1].textContent=details?.team_a||"Team A";$("team").options[2].textContent=details?.team_b||"Team B";
  const match=matches.find(m=>m.analysis_id===key);meta=match.metadata;
  overlay.width=meta.width;overlay.height=meta.height;$("seek").max=meta.frame_count-1;$("start").value=0;$("end").value=Math.min(89,meta.frame_count-1);
  $("clock").textContent="Waiting for decoded frame";$("quality").textContent="Loading registered source footage";
  video.src="./media?"+query();video.load();
}
const entry=new URLSearchParams(location.search);
let entryFrame=entry.has("frame")?Number(entry.get("frame")):null;
const site=new URL(location.pathname.startsWith("/tactical/")?"/":"http://127.0.0.1:8766/",location.href);
$("siteHome").href=site.href;
$("openChaal").onclick=()=>{$("openChaal").href=new URL("app/?"+new URLSearchParams({section:"projects",match:key||"",frame:current}),site).href;video.pause();};
$("openStudio").href=new URL("v2/",site).href;
$("openStudio").onclick=()=>{
  video.pause();
  const destination=new URL("v2/",site);
  destination.search=new URLSearchParams({match:key||"",frame:current});
  $("openStudio").href=destination.href;
};
video.addEventListener("loadedmetadata",()=>{
  if(Number.isInteger(entryFrame)&&entryFrame>=0){const target=entryFrame;entryFrame=null;seek(target)}
});
let matches=[];
try{matches=await request("./api/matches");$("match").replaceChildren(...matches.map(m=>new Option(m.title||m.analysis_id,m.analysis_id)));$("match").onchange=()=>{entryFrame=null;open()};
if(matches.some(m=>m.analysis_id===entry.get("match")))$("match").value=entry.get("match");
if(entry.has("preset")&&[...$("preset").options].some(o=>o.value===entry.get("preset"))){$("preset").value=entry.get("preset");$("preset").dispatchEvent(new Event("change"));if(entry.get("preset")==="Calibration diagnostics")$("view").value="cleanboth";}
if(location.pathname.startsWith("/tactical/")){try{const info=await request("/api/product/library");for(const row of info.projects){const option=[...$("match").options].find(o=>o.value===row.analysis_id);if(option)option.textContent=row.title||row.analysis_id;}window.chaalProjectInfo=info.projects;}catch{}}
if(matches.length)await open();else $("quality").textContent="No registered analyses. Add footage through the existing local application first."}
catch(e){$("quality").textContent=e.message}
window.tactical={get bundle(){return bundle},get report(){return report},seek,analyze,get frame(){return current},layers:layerState};
