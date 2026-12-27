const fmt=n=>n.toFixed(1)+" m";
const span=(pts,i)=>Math.max(...pts.map(p=>p[i]))-Math.min(...pts.map(p=>p[i]));
function readShape(input, teams, memory, message, draw){
 const {focus,topic}=memory;
 const text=input.toLowerCase().trim();
 draw();
 if(/\b(frame|seconds?|minutes?|project|psg|inter|yesterday|earlier|later|before|after|previous|next|ago)\b|\d+:\d+/.test(text.replace(/this frame/g,'')))
   return message('Use the match selector and timeline slider to set the moment. I can read one selected snapshot at a time.');
 if(/\b(goal|pass\w*|possess\w*|ball|press\w*|counterpress\w*|formation|speed|offside|defending|attacking|manager|coach|won|win|lose|lost|player|who scored)\b|\d-\d/.test(text))
   return message('These positions alone cannot establish that. I would need the sequence, ball context and reliable roles. I can check the spacing of the visible groups.');
 const named=text.match(/\bteam\s*([12])\b/);
 if(/team\s*\d/.test(text)&&!named)return message('Choose Team 1 or Team 2.');
 const target=named?+named[1]-1:/other (team|side)/.test(text)?1-focus:focus;
 let intent=/what if|squeeze|tuck in/.test(text)?'scenario':
   /compare|which|both|wider|narrower|deeper|more compact/.test(text)?'compare':
   /why|sure|evidence|prove|challenge|mislead/.test(text)?'challenge':
   /shape|wide|width|depth|deep|compact|narrow|spacing|spread|see here/.test(text)?'shape':
   /other (team|side)|what about team/.test(text)?(topic==='challenge'?'challenge':'shape'):null;
 if(!intent)return message('I can compare visible groups, explain their width and depth, or sketch a narrower shape. Try “How wide is Team 1?”');
 if(intent==='scenario'&&(!/narrow|squeeze|tuck in/.test(text)||/\d+\s*(%|metre|meter|m\b)/.test(text)))
   return message('The available sketch moves the group 20% closer to its lateral centre. Choose “Squeeze inside” to try it.');
 memory.focus=target;memory.topic=intent;
 const t=teams[target],name='Team '+(target+1);
 if(intent==='compare'){
   if(teams.some(x=>!x.points))return message('I need two usable groups. '+teams.find(x=>!x.points).reason);
   const lines=[1,0].map((axis,i)=>{
     const [a,b]=teams.map(x=>span(x.points,axis));
     return (i?'Depth':'Width')+' · '+fmt(a)+' vs '+fmt(b)+'. '+(Math.abs(a-b)<.1?'Nearly equal.':'Team '+(a>b?1:2)+' is '+fmt(Math.abs(a-b))+(i?' deeper.':' wider.'));
   });
   return message('Team 1 vs Team 2 ('+teams.map(x=>x.points.length).join(' vs ')+' visible)\n'+lines.join('\n')+'\nA narrower group can still leave gaps between lines. Check who is out of view before judging the block.');
 }
 if(!t.points)return message(name+' · '+t.reason+' I’m withholding this reading.');
 const w=span(t.points,1),d=span(t.points,0);
 const lead=name+' · '+t.points.length+' visible outfield tracks\n';
 if(intent==='scenario'){
   draw(target);
   return message(lead+'Hypothetical · Move each marker 20% toward the group’s average lateral position. Width goes from '+fmt(w)+' to '+fmt(.8*w)+'. Depth stays at '+fmt(d)+'.\nThat could help close central lanes, but a quick switch could expose the flank. The opposition stays fixed in this sketch.',false,target);
 }
 if(intent==='challenge'){
   const ys=t.points.map(p=>p[1]).sort((a,b)=>a-b);
   const drop=Math.max(ys[1]-ys[0],ys.at(-1)-ys.at(-2));
   return message(lead+'Width is the distance across the pitch between the two outermost markers. Leave out the more isolated edge marker and '+fmt(w)+' becomes '+fmt(w-drop)+'.\nThis sensitivity check shows how a missing runner can affect the reading. It cannot establish a deliberate tactical shift.');
 }
 message(lead+'The group spans '+fmt(w)+' across the pitch and '+fmt(d)+' along it. '+(Math.abs(w-d)<.1?'The spans are similar.':w>d?'It stretches more across the pitch.':'It stretches more along the pitch.')+'\nTo judge compactness, check the gaps inside that outline. A single wide runner can stretch the measurement.');
}
export {readShape};
