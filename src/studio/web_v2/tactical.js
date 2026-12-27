import {inspectSeries} from "./sequenceQuestions.js";

// Original coaching summaries. The source links support concepts, never match events.
const lessons = [
  {
    pattern:/\b(counter ?press\w*|gegenpress\w*)\b/,
    name:"Counterpressing",
    idea:"When possession changes, the nearest player pressures the new ball carrier while teammates close the exits. The first win can be forcing a backwards pass, even if the ball stays with the opponent.",
    check:"Find the turnover first. Replay the next touches. Does a teammate block the forward outlet while the nearest player closes down? A lone chase gives me little evidence of coordinated pressure.",
    risk:"If the first challenge is bypassed, several players may be on the wrong side of the ball. If there’s no cover behind the press, delaying and recovering centrally may be safer.",
    credit:"Noureddine Boubou · 12 Jul 2022",
    path:"practice/elite-sessions/transition-to-defending/counter-pressing.php"
  },
  {
    pattern:/\brest defen[cs]\w*\b/,
    name:"Rest defence",
    idea:"While your side attacks, some players are already positioned to deal with a turnover. Look at who protects the centre and who can cover a run behind them.",
    check:"Freeze just before possession changes. Locate the opponent’s highest outlet, then ask who could slow that player and who would protect the space behind the challenge.",
    risk:"Keeping another player behind the attack can improve cover but removes a passing option further forward. Check whether one opponent can still pin two defenders.",
    credit:"FIFA · 28 May 2026",
    path:"game/game-analysis/world-class-tactics/france-rest-attack-enhances-counter-attacking-efficiency.php"
  },
  {
    pattern:/\b(switch(?:es|ing|ed)? (?:of |the )?(?:play|flanks?|sides?)|weak side)\b/,
    name:"Switching play",
    idea:"Draw opponents toward one flank and move the ball across before the block can shift. A diagonal is one route. A short relay through the middle can also free the far-side receiver.",
    check:"Pause before the switch. Is the far-side player wide enough to receive? On arrival, can they play forward before the nearest defender gets across?",
    risk:"A slow switch gives the defence time to slide. If the far side is covered, recycle the ball or use the central space left by a defender moving out.",
    credit:"Ben Bartlett · 22 Feb 2022",
    path:"practice/elite-sessions/in-possession/switching--play.php"
  }
];

export function coaching(question, memory){
  const q=question.toLowerCase().replace(/[-‐‑–]/g," ");
  const hits=lessons.filter(l=>l.pattern.test(q));
  const risk=/\b(risks?|downside|trade off|danger|backfire|fail\w*|instead|alternative\w*)\b/.test(q);
  const check=/\b(here|this clip|this match|they|did|evidence|spot|look for|recognise|recognize|identify|tell|example)\b/.test(q);
  const prior=memory.lesson;
  const follow=/^(and |but )?(how|what|why|when|show|give|could|is|did|risk|alternative|evidence)\b/.test(q);
  const selected=hits.length?hits:prior && follow && (risk||check)?[prior]:[];
  if(!selected.length)return null;
  memory.lesson=selected.length===1?selected[0]:null;
  return selected.map(l=>({
    text:l.name+" · Coaching guide\n"+(risk?l.risk:check?l.check:l.idea)+
      (check?"\nI can’t confirm this event from the mapped players alone.":""),
    credit:l.credit,url:"https://www.fifatrainingcentre.com/en/"+l.path
  }));
}

// Read a single uninterrupted interval. Do not bridge missing data or mix track sets.
export function reviewShape(frames,g,groups,onSeries=()=>{},request={metric:"width"}){
  if(frames.length<2 || frames.some((f,i)=>!f || !Number.isFinite(f.timestamp) ||
    (i && (f.cut!==false || f.frame!==frames[i-1].frame+1 || f.timestamp<=frames[i-1].timestamp))))
    return "Choose consecutive frames within one shot. A cut, time gap or missing frame breaks this selection.";
  if(frames.some(f=>f.calibration?.available!==true))
    return "Some frames have no mapping. Shorten the selection to a mapped sequence.";
  if(request.track!=null && frames.some(f=>f.players.filter(p=>p.original_track_id===request.track).length!==1))
    return "Track #"+request.track+" is missing or duplicated in this interval. Choose a shorter range.";
  const rows=frames.map(f=>groups(f,g));
  const lines=[0,1].filter(i=>(request.team==null||request.team===i) &&
    (request.track==null||frames.every(f=>f.players.some(p=>p.original_track_id===request.track&&p.team==="TEAM_"+(i+1))))).map(i=>{
    const name=i?"Team B":"Team A";
    const sets=rows.map(r=>r[i]);
    const bad=sets.find(s=>!s.points);
    if(bad)return name+" · "+bad.reason;
    const all=new Set(sets.flatMap(s=>s.ids));
    const stable=sets[0].ids.filter(id=>sets.every(s=>s.ids.includes(id)));
    if(stable.length<3)return name+" · Fewer than three tracks remain visible throughout. I’m withholding the comparison.";
    const samples=sets.map(s=>stable.map(id=>s.points[s.ids.indexOf(id)]));
    const result=inspectSeries(name,stable,samples,request);
    if(!result)return "";
    onSeries(result);
    const {values,label,detail}=result;
    return name+" · "+stable.length+" continuous tracks, "+(all.size-stable.length)+" excluded\n"+
      label+" "+values[0].toFixed(1)+" → "+values.at(-1).toFixed(1)+" m. "+detail;
  }).filter(Boolean);
  if(!lines.length)return "Track #"+request.track+" isn’t continuously mapped in an eligible group. Try a shorter range.";
  return "Partial groups only · "+frames.length+" frames · "+(frames.at(-1).timestamp-frames[0].timestamp).toFixed(2)+
    " s\n"+lines.join("\n\n")+"\nSame track numbers can still hide identity swaps. Camera mapping can also shift.";
}
