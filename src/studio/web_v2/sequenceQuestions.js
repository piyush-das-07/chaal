// Parse only supported evidence requests. All frame access remains in Match Studio.
export function sequenceRequest(input,previous,selected=[]){
  const q=input.toLowerCase().replace(/[?!.,]+$/,"").trim();
  const range=q.match(/\b(?:frames?|f)\s*(\d+)\s*(?:to|through|[-–]|and)\s*(?:frames?|f)?\s*(\d+)\b/);
  const named=q.match(/\bteam\s*([ab12])\b/);
  const other=/\bother (?:team|side)\b/.test(q);
  const selectedTrack=/\bselected (?:player|track|tracklet)\b/.test(q);
  const number=q.match(/(?:#|\btrack(?:let)?\s+)(\d+)\b/);
  const player=selectedTrack||number;
  const follow=/^(?:and |what about |show |how about )?(?:the )?(?:depth|width|spacing|other team|other side|team [ab12]|why|who changed it|who stretched it|who made the difference|which players|explain that|challenge it|could this be misleading|show me why|debrief|summarise|summarize|did they get more compact)$/.test(q);
  const fresh=/^(?:review (?:the )?(?:range|sequence|selection)|what changed|how (?:did|has) (?:their |the )?(?:shape|width|depth|spacing) changed?)$/.test(q);
  const debrief=/\b(debrief|compact\w*|summari[sz]e)\b/.test(q);
  if(!range&&!fresh&&!player&&!(previous&&follow)&&! /^(debrief|summarise|summarize|did they get more compact)$/.test(q)){
    if(/^(who stretched it|what about spacing|who changed it)$/.test(q))
      return {error:"Review a sequence first, for example “Team A frames 0–30”."};
    return null;
  }
  if(/\bteam\s+[a-z0-9]+\b/.test(q)&&!named&&!other&&!/\bteam (shape|spacing|width|depth)\b/.test(q))
    return {error:"Choose Team A or Team B."};
  if(/\b(goal|score\w*|possess\w*|pass\w*|press\w*|ball|offside|formation|speed|sprint\w*|foul\w*|tackle\w*|manager|won|assist\w*)\b/.test(q))
    return {error:"This review measures group spacing and track movement. It can’t establish that event or role."};
  if(/\b(?:seconds?|minutes?|yesterday|earlier|later|psg|project\d*|inter)\b/.test(q) ||
     (!range && /\bframes?\b/.test(q)) || (q.match(/#/g)||[]).length>1)
    return {error:"Use one track and one frame range from the current match, for example “Track #2 frames 0–60”."};
  if(selectedTrack&&selected.length!==1)return {error:"Select one track on the pitch or video, then ask again."};
  const prior=range||fresh?null:previous;
  const track=selectedTrack?selected[0]:number?Number(number[1]):null;
  const team=named?Number("b2".includes(named[1])):other&&prior?.team!=null?1-prior.team:prior?.team??null;
  if(other&&team==null)return {error:"Which group should I review, Team A or Team B?"};
  return {
    range:range?[Number(range[1]),Number(range[2])]:prior?.range,
    track,team:track!=null&&!named?null:team,debrief,
    metric:/\bdepth\b/.test(q)?"depth":/\bspacing\b/.test(q)?"spacing":/\bwidth\b/.test(q)?"width":prior?.metric||"width",
    explain:/\b(who|why|explain|challenge|misleading|which players)\b/.test(q)
  };
}

const metres=value=>value.toFixed(1)+" m";
const distance=(a,b)=>Math.hypot(a[0]-b[0],a[1]-b[1]);
const delta=(a,b)=>Math.abs(b-a)<.05?"less than 0.05 m change":metres(Math.abs(b-a))+(b>a?" increase":" decrease");
function measure(points,metric){
  if(metric==="spacing"){
    const nearest=points.map((p,i)=>Math.min(...points.map((s,j)=>i===j?Infinity:distance(p,s))));
    return nearest.reduce((a,b)=>a+b,0)/points.length;
  }
  const axis=metric==="depth"?0:1;
  const values=points.map(p=>p[axis]);
  return Math.max(...values)-Math.min(...values);
}

function summary(start,end){
  const metrics=["width","depth","spacing"];
  const changes=metrics.map(m=>measure(end,m)-measure(start,m));
  // The tolerance is half a display unit, not a tactical significance threshold.
  const signs=changes.map(v=>Math.abs(v)<.05?0:Math.sign(v));
  const headline=signs.every(x=>x<0)?"The group tightened on all three measures.":
    signs.every(x=>x>0)?"The group spread out on all three measures.":
    signs.includes(1)&&signs.includes(-1)?"The measures disagree. A single compactness label would hide that.":
    "There’s no clear change across all three measures.";
  return headline+"\n"+["Width","Depth","Mean nearest-neighbour spacing"].map((label,i)=>
    label+" · "+delta(0,changes[i])).join("\n")+
    "\nThese are endpoint differences. Check the intervening frames before calling it a pattern.";
}

export function inspectSeries(name,ids,samples,request){
  const {metric,track,explain}=request;
  const index=ids.indexOf(track);
  if(track!=null&&index<0)return null;
  const label=track!=null?"Nearest group member to #"+track:
    metric==="spacing"?"Mean nearest-neighbour distance":metric==="depth"?"Depth":"Width";
  const closest=points=>points.map((p,i)=>({id:ids[i],d:distance(p,points[index])}))
    .filter((_,i)=>i!==index).sort((a,b)=>a.d-b.d)[0];
  const values=samples.map(points=>index>=0?closest(points).d:measure(points,metric));
  const a=samples[0],b=samples.at(-1);
  let detail=delta(values[0],values.at(-1))+".";
  if(index>=0){
    detail+=" Closest at start #"+closest(a).id+", at end #"+closest(b).id+
      ". Track #"+track+" moves "+metres(distance(a[index],b[index]))+
      " between endpoints. This is straight-line displacement within the map.";
  }else if(request.debrief){
    detail="\n"+summary(a,b);
  }else if(explain){
    const change=values.at(-1)-values[0];
    const effects=ids.map((id,i)=>{
      const omit=points=>measure(points.filter((_,j)=>j!==i),metric);
      const from=omit(a),to=omit(b);
      return {id,from,to,effect:Math.abs(change-(to-from))};
    }).sort((x,y)=>y.effect-x.effect);
    const top=effects[0],ties=effects.filter(x=>top.effect-x.effect<.05);
    if(top.effect<.05)detail+=" Removing any one track alters the change by less than 0.05 m.";
    else detail+="\nMost sensitive to "+ties.map(x=>"#"+x.id).join(", ")+
      ". Without #"+top.id+", "+metres(top.from)+" → "+metres(top.to)+" ("+delta(top.from,top.to)+
      "). This checks sensitivity, not who caused the change.";
  }
  return {name,label,values,detail,ids,start:a,end:b,index,metric};
}
