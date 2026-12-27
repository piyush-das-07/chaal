import {readShape} from "./shapeConversation.js";
import {palette} from "./pitch.js";
import {coaching,reviewShape} from "./tactical.js";
import {sequenceRequest} from "./sequenceQuestions.js";

function groups(frame,g){
  return ["TEAM_1","TEAM_2"].map(team=>{
    const rows=frame.players.filter(p=>p.team===team && p.role==="OUTFIELD_PLAYER" &&
      p.original_track_id!=null && Number.isFinite(p.pitch?.x) && Number.isFinite(p.pitch?.y) &&
      Math.abs(p.pitch.x)<=g.length/2 && Math.abs(p.pitch.y)<=g.width/2);
    if(rows.length>10)return {reason:"More than ten outfield tracks. Check roles and duplicates."};
    if(rows.length<3 || new Set(rows.map(p=>p.original_track_id)).size!==rows.length)
      return {reason:"Too few usable positions or conflicting track IDs."};
    return {points:rows.map(p=>[p.pitch.x,p.pitch.y]),
      ids:rows.map(p=>p.original_track_id)};
  });
}

// A schematic attached to the answer stays tied to the original snapshot.
function sketch(teams,target,g){
  const c=document.createElement("canvas"),ctx=c.getContext("2d");
  c.width=630;c.height=Math.round(630*g.width/g.length);
  c.setAttribute("aria-label","Hypothetical squeeze. Rings mark the original positions.");
  const scale=600/g.length;
  ctx.translate(315,c.height/2);ctx.scale(scale,scale);
  ctx.lineWidth=.35;ctx.strokeStyle="#57756d";
  ctx.strokeRect(-g.length/2,-g.width/2,g.length,g.width);
  ctx.strokeRect(0,-g.width/2,0,g.width);
  teams.forEach(({points},i)=>{
    if(!points)return;
    ctx.fillStyle=ctx.strokeStyle=palette["TEAM_"+(i+1)];
    const mean=points.reduce((sum,p)=>sum+p[1],0)/points.length;
    for(const [x,y] of points){
      if(i===target){ctx.beginPath();ctx.arc(x,y,1.5,0,7);ctx.stroke()}
      ctx.beginPath();ctx.arc(x,i===target?mean+.8*(y-mean):y,1.1,0,7);ctx.fill();
    }
  });
  return c;
}

export function mountUstad({state,seek,pause,getFrame,getGeometry,open,readFrame,getFps,getCount}){
  const panel=document.createElement("aside"),button=document.getElementById("toggleUstad");
  panel.id="ustad";panel.className="panel";
  panel.innerHTML=`<div class="panel-header"><strong>Ustad by Chaal</strong>
    <button type="button" data-clear>Clear</button><button data-close-ustad aria-label="Close Ustad">×</button></div>
    <div class="u-context"></div><div class="u-log" role="log" aria-live="polite"></div>
    <div class="u-prompts"></div>
    <form><input maxlength="220" autocomplete="off" placeholder="Ask about tactics…" aria-label="Ask Ustad" required><button>Ask ↑</button></form>
    <small>Local rules · Estimated positions · Both teams</small>`;
  document.getElementById("workspace").append(panel);
  const find=s=>panel.querySelector(s), log=find(".u-log"), input=find("input");
  let memory;
  function append(text,who=""){
    const el=document.createElement("div");el.className="u-line "+who;
    el.textContent=text;log.append(el);log.scrollTop=log.scrollHeight;return el;
  }
  function reset(){
    memory={focus:state.team==="TEAM_2"?1:0,topic:"shape"};
    log.replaceChildren();input.value="";find(".u-context").textContent="Waiting for footage";
    append("Try “Team A frames 0–30”, then “Who stretched it?” or “What about depth?” Select a player on the pitch to review their spacing.");
  }
  function sync(){
    if(panel.hidden)return;
    const text=state.match+" · Frame "+state.frame;
    if(find(".u-context").textContent!==text)find(".u-context").textContent=text;
  }
  function show(value){
    panel.hidden=!value;button.setAttribute("aria-expanded",String(value));
    document.body.classList.toggle("ustad-open",value);sync();
  }
  function link(line,f,match,label="Frame "){
    const button=document.createElement("button");
    button.textContent="↗ "+label+f.frame+" · "+f.timestamp.toFixed(3)+" s";
    button.onclick=()=>{if(match===state.match)seek(f.frame)};
    line.append(button);
  }
  async function sequence(g,match,request){
    const fps=getFps();
    const [first,last]=request.range||state.interval||[Math.max(0,state.frame-Math.round(2*fps)),state.frame];
    if(!Number.isFinite(fps)||fps<=0||!Number.isInteger(first)||!Number.isInteger(last)||
      first<0||last>=getCount()||last<=first||last-first>Math.min(299,5*fps))
      return append("Move forward a few frames or select a range up to 5 seconds (300 frames maximum).");
    const context={...request,range:[first,last]};
    memory.sequence=context;
    const line=append("Checking frames "+first+"–"+last+"…");
    try{
      const frames=await Promise.all(Array.from({length:last-first+1},(_,i)=>readFrame(first+i)));
      if(!log.contains(line)||match!==state.match)return;
      if(frames.some((f,i)=>f?.frame!==first+i))throw Error("Missing frames");
      const series=[];
      line.textContent="F"+first+"–"+last+" · "+reviewShape(frames,g,groups,s=>series.push(s),request);
      for(const {name,values,label,ids,start,end,index} of series){
        const chart=document.createElement("canvas");
        chart.width=600;chart.height=100;
        const low=values.indexOf(Math.min(...values)),high=values.indexOf(Math.max(...values));
        const ceiling=Math.max(5,5*Math.ceil(values[high]/5));
        chart.setAttribute("aria-label",name+" "+label+" over time, zero to "+ceiling+" metres");
        const ctx=chart.getContext("2d");
        ctx.lineWidth=4;ctx.strokeStyle=palette[name==="Team A"?"TEAM_1":"TEAM_2"];
        ctx.beginPath();
        values.forEach((w,i)=>ctx.lineTo(4+592*i/(values.length-1),96-92*w/ceiling));
        ctx.stroke();
        const readout=document.createElement("output");
        const point=e=>Math.round(Math.max(0,Math.min(1,(e.offsetX*600/chart.clientWidth-4)/592))*(frames.length-1));
        chart.onpointermove=e=>{const i=point(e);readout.textContent="F"+frames[i].frame+" · "+values[i].toFixed(2)+" m"};
        chart.onclick=e=>{if(match===state.match)seek(frames[point(e)].frame)};
        chart.className="u-series";
        readout.textContent="Click the chart to seek";
        line.append(document.createTextNode("\n\n"+name+" · "+label+" · 0–"+ceiling+" m"),chart,readout);
        link(line,frames[low],match,(low===high?"Constant ":"Min ")+values[low].toFixed(1)+" m · F");
        if(low!==high)link(line,frames[high],match,"Max "+values[high].toFixed(1)+" m · F");
        const tracks=document.createElement("details");
        const title=document.createElement("summary");
        title.textContent="Explore "+name+" tracks";
        tracks.append(title);
        ids.forEach((id,i)=>{
          const b=document.createElement("button");
          const movement=Math.hypot(start[i][0]-end[i][0],start[i][1]-end[i][1]);
          b.textContent="#"+id+" · "+movement.toFixed(1)+" m displacement";
          b.disabled=i===index;
          b.onclick=()=>ask("Track #"+id+" frames "+first+"–"+last);
          tracks.append(b);
        });
        line.append(tracks);
      }
      line.append(document.createTextNode("\nRange endpoints"));
      link(line,frames[0],match);link(line,frames.at(-1),match);
      if(series.length){
        const options=document.createElement("div");
        options.className="u-follow";
        for(const word of ["Debrief","Width","Depth","Spacing","Explain"]){
          const b=document.createElement("button");
          b.textContent=word;
          const target=request.team==null?"":"Team "+(request.team?"B":"A")+" ";
          b.onclick=()=>ask(target+word+" "+(word==="Explain"?request.metric+" ":"")+"frames "+first+"–"+last);
          options.append(b);
        }
        line.append(options);
      }
      log.scrollTop=log.scrollHeight;
    }catch{
      if(memory.sequence===context)memory.sequence=null;
      if(log.contains(line))line.textContent="I couldn’t read that range. Try a shorter selection.";
    }
  }
  function ask(question){
    if(!question.trim())return;
    pause();append(question,"u-user");input.value="";
    const f=getFrame(),g=getGeometry(),match=state.match;
    const request=sequenceRequest(question,memory.sequence,state.selected);
    if(request){
      memory.lesson=null;
      if(request.error)return append(request.error);
      if(!g || g.sport!=="football")return append("Open a football analysis first.");
      return sequence(g,match,request);
    }
    memory.sequence=null;
    const guidance=coaching(question,memory);
    if(guidance){
      for(const item of guidance){
        const line=append(item.text),source=document.createElement("a");
        source.href=item.url;source.target="_blank";source.rel="noopener noreferrer";
        source.textContent="FIFA Training Centre ↗ · "+item.credit;
        line.append(source);
      }
      if(guidance.length===1)append("Try “What’s the risk?” or “How do I spot it?”");
      return;
    }
    memory.lesson=null;
    if(!g || g.sport!=="football" || f?.frame!==state.frame || !f.calibration?.available)
      return append("I need a mapped football frame. Try a different moment on the timeline.");
    const teams=groups(f,g);
    const prompt=question.replace(/\bteam\s+([ab])\b/gi,(_,letter)=>"team "+(letter.toLowerCase()==="a"?1:2));
    readShape(prompt,teams,memory,(body,_,target=-1)=>{
      const line=append(body.replaceAll("Team 1","Team A").replaceAll("Team 2","Team B"));
      if(target>=0)line.append(sketch(teams,target,g),document.createTextNode("Rings show original positions."));
      link(line,f,match);log.scrollTop=log.scrollHeight;
    },()=>{});
  }
  for(const [label,text] of [["Compare","Which team is wider?"],["Team A","Team A shape"],["Team B","Team B shape"],["Challenge","Could this be misleading?"],["What if","What if we squeeze inside?"]]){
    const b=document.createElement("button");b.textContent=label;b.onclick=()=>ask(text);find(".u-prompts").append(b);
  }
  const menu=document.createElement("select");
  menu.setAttribute("aria-label","Tactical questions");
  for(const title of ["Explore…","Review sequence","Explain counterpressing","Explain rest defence","Explain switching play","How do I spot it?","What’s the risk?","Review selected player","Who stretched it?","What about spacing?","Debrief"])
    menu.add(new Option(title,title));
  menu.title="Review the selected range or the last two seconds, or explore a coaching concept.";
  menu.onchange=()=>{if(menu.selectedIndex)ask(menu.value);menu.selectedIndex=0};
  find(".u-prompts").append(menu);
  find("form").onsubmit=e=>{e.preventDefault();ask(input.value)};
  find("[data-clear]").onclick=()=>{reset();sync()};
  find("[data-close-ustad]").onclick=()=>show(false);
  button.onclick=()=>show(panel.hidden);
  document.getElementById("toggleInspector").addEventListener("click",e=>{
    if(!panel.hidden){show(false);if(state.inspector)e.stopImmediatePropagation()}
  },true);
  panel.onkeydown=e=>{e.stopPropagation();if(e.key==="Escape"){show(false);button.focus()}};
  reset();show(open);
  return {reset,sync};
}
