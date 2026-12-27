const find = selector => document.querySelector(selector);
// Keep the headline within its column when the preferred system font is absent.
const headline=find("h1");
new ResizeObserver(()=>{
  const ratio=headline.clientWidth/headline.scrollWidth;
  headline.style.transform="scaleX("+Math.min(1,ratio)+")";
}).observe(headline);

const teams = [
  [[55,194],[141,81],[124,163],[135,260],[180,329],[225,147],[316,218],[265,303],[395,66],[445,199],[407,313]],
  [[552,191],[475,132],[496,182],[484,245],[455,298],[359,117],[394,177],[365,256],[340,333],[274,109],[233,231]]
];
// Scripted paths use the pitch viewBox coordinates, independent of match data.
const plays=[
  {runner:8,defender:1,run:"M395 66 Q434 49 493 70",pass:"M332 214 Q370 105 477 75",shift:[24,-30],release:.22,
   lesson:"The defence has narrowed around the ball. Number 7 holds the far touchline, giving the midfielder a way out of pressure.",
   cue:"Watch 7 stay wide as the full-back turns to chase."},
  {runner:9,defender:2,run:"M445 199 Q458 231 536 214",pass:"M332 214 Q417 218 521 213",shift:[24,14],release:.22,
   lesson:"Number 9 bends the run between two defenders. The midfielder plays into the gap before the striker reaches it.",
   cue:"Pause at release. Is 9 still behind the defensive line?"},
  {runner:7,defender:4,run:"M265 303 C330 360 427 368 505 339",pass:"M419 321 Q458 348 491 346",shift:[-28,5],release:.6,
   lesson:"Number 11 draws the defender towards the ball. Number 3 arrives from deep and passes the winger on the outside.",
   cue:"Follow 3. Notice how late 11 releases the ball."}
];
const numbers=[1,2,4,5,6,10,8,3,7,9,11];
function svgNode(tag,attrs,parent) {
  const node=document.createElementNS("http://www.w3.org/2000/svg",tag);
  for(const [name,value] of Object.entries(attrs)) node.setAttribute(name,value);
  parent.append(node);
  return node;
}
function move(node,x,y){node.setAttribute("transform","translate("+x+" "+y+")")}
const players=teams.map((team,side)=>team.map(([x,y],i)=>{
  const group=svgNode("g",{},find("#players"));
  move(group,x,y);
  svgNode("circle",{r:12,fill:side?"#242228":"#6740bd"},group);
  const number=svgNode("text",{"text-anchor":"middle",y:4.6,fill:"white","font-size":13,"font-weight":700},group);
  number.textContent=side?i+1:numbers[i];
  return group;
}));

// Static prints with editorial notes. The playbook uses separate, fictional positions.
const moments=[
  ["Mexico City / 1986", "Maradona’s solo run against England. Look past the dribble. When does the next defender have to commit?"],
  ["Porto / 2009", "Cristiano Ronaldo’s Puskás Award winner against Porto. Watch the space in front of him. Who could have closed him down before the strike?"],
  ["Madrid / 2017", "Messi holds up his No. 10 after a last-minute winner at the Bernabéu. Rewind the move. How does he find space for the cutback?"]
];
const prints=[...document.querySelectorAll(".prints button")];
let currentPrint=1;
function showPrint(index) {
  currentPrint=(index+prints.length)%prints.length;
  prints.forEach((button,i)=>button.setAttribute("aria-pressed",i===currentPrint));
  const [place,note]=moments[currentPrint];
  find("#location").textContent=place;
  find("#moment").textContent=note;
}
prints.forEach((button,i)=>button.onclick=()=>showPrint(i));
find("#prevPrint").onclick=()=>showPrint(currentPrint-1);
find("#nextPrint").onclick=()=>showPrint(currentPrint+1);
showPrint(1);

// Prepared teaching diagrams only. No match or analyst service is called here.
const examples=[
  "Purple stretches closer to both touchlines. Look at the two widest players before deciding whether the middle is exposed.",
  "The rings show where purple started. Moving inside shortens the gaps through the middle but leaves more room for a switch to the far side.",
  "Two wide players have dropped out of view. That makes purple look narrower. Look for both players in the footage before calling this a tactical change."
];
const questions=[...document.querySelectorAll(".questions button")];
function diagram(index) {
  questions.forEach((button,i)=>button.setAttribute("aria-pressed",i===index));
  find("#reply").textContent=examples[index];
  find("#shape").setAttribute("aria-label",examples[index]);
  for(const id of ["#samplePlayers","#ghosts","#widths"]) find(id).replaceChildren();
  teams.forEach((side,i)=>{
    const color=i?"#f5f2fc":"#b497ff";
    const ys=[];
    side.slice(1).forEach(([x,y],n)=>{
      const px= i ? 315+(x-230)*.75 : 75+(x-120)*.63;
      const py=165+(y-198)*(i ? .74 : 1);
      const missing=index===2 && !i && (n===7||n===0);
      if(!i && (index===1||missing)){
        svgNode("circle",{cx:px,cy:py,r:9,stroke:color,fill:"none","stroke-dasharray":missing?"3 3":"none"},find("#ghosts"));
      }
      if(missing) return;
      const shown=index===1&&!i?165+(py-165)*.62:py;
      ys.push(shown);
      svgNode("circle",{cx:px,cy:shown,r:8,fill:color},find("#samplePlayers"));
    });
    const edge=i?565:35, low=Math.min(...ys), high=Math.max(...ys);
    svgNode("path",{d:"M"+edge+" "+low+"V"+high+"m-7 0h14M"+(edge-7)+" "+low+"h14",stroke:color,"stroke-width":2},find("#widths"));
  });
}
questions.forEach((button,i)=>button.onclick=()=>diagram(i));
diagram(0);

const lenses=[...document.querySelectorAll(".lenses button")];
let lens=0;
function layer(){
  const focus=players[0][selected.runner];
  for(const group of players.flat()) group.style.opacity=lens===2&&group!==focus ? .24 : 1;
  find("#route").style.display=lens===0?"":"none";
  find("#run").style.display=lens===1?"none":"";
  find("#outline").style.display=lens===1?"":"none";
  if(lens===1){
    const points=[1,8,9,10,7,4,3,2].map(i=>{
      const matrix=players[0][i].transform.baseVal.getItem(0).matrix;
      return matrix.e+","+matrix.f;
    });
    find("#outline").setAttribute("points",points.join(" "));
  }
}
lenses.forEach((button,i)=>button.onclick=()=>{
  lens=i;
  lenses.forEach((item,j)=>item.setAttribute("aria-pressed",i===j));
  layer();
});
const play=find("#play"), seek=find("#seek"), options=[...document.querySelectorAll(".plays button")];
let selected, animation;
function at(id,t) {
  const path=find(id);
  return path.getPointAtLength(path.getTotalLength()*t);
}
function render(ms) {
  const t=ms/4000;
  const {runner,defender,shift,release}=selected;
  const ball=at("#route",Math.max(0,(t-release)/(1-release)));
  const position=at("#run",t);
  const [x,y]=teams[1][defender];
  move(players[0][runner],position.x,position.y);
  move(players[1][defender],x+shift[0]*t,y+shift[1]*t);
  find("#ball").setAttribute("cx",ball.x);
  find("#ball").setAttribute("cy",ball.y);
  if(lens===1) layer();
  seek.value=ms;
  find("output").value=(ms/1000).toFixed(1)+"s";
}
function pause() {
  cancelAnimationFrame(animation);
  animation=null;
  play.textContent="▶";
  play.setAttribute("aria-label","Play sequence");
}
play.onclick=()=>{
  if(animation) return pause();
  const start=performance.now()-(seek.valueAsNumber===4000?0:seek.valueAsNumber);
  play.textContent="Ⅱ";
  play.setAttribute("aria-label","Pause sequence");
  function tick(now) {
    const ms=Math.max(0,Math.min(4000,now-start));
    render(ms);
    if(ms>=4000) pause();
    else animation=requestAnimationFrame(tick);
  }
  animation=requestAnimationFrame(tick);
};
seek.oninput=()=>{pause();render(seek.valueAsNumber)};
find("#reset").onclick=()=>{pause();render(0)};
function selectPlay(index) {
  pause();
  if(selected) render(0);
  selected=plays[index];
  options.forEach((button,i)=>button.setAttribute("aria-pressed",i===index));
  find("#lesson").textContent=selected.lesson;
  find("#cue").textContent=selected.cue;
  find("figure svg").setAttribute("aria-label",options[index].textContent+" illustrated on a football pitch");
  find("#route").setAttribute("d",selected.pass);
  find("#run").setAttribute("d",selected.run);
  render(0);
  layer();
}
options.forEach((button,i)=>button.onclick=()=>{selectPlay(i);updateBookmark()});
selectPlay(0);

// Ephemeral bookmarks illustrate the Studio workflow without saving account data.
const bookmarks=new Map();
const recall=find("#recall");
function updateBookmark(){
  const ms=bookmarks.get(selected);
  recall.disabled=ms===undefined;
  recall.textContent=recall.disabled?"No bookmark":"Return to "+(ms/1000).toFixed(1)+"s";
}
find("#release").onclick=()=>{pause();render(selected.release*4000)};
find("#saveFrame").onclick=()=>{
  pause();
  bookmarks.set(selected,seek.valueAsNumber);
  updateBookmark();
};
recall.onclick=()=>{pause();render(bookmarks.get(selected))};


const signup=location.pathname==="/signup";
if(signup || location.pathname==="/login"){
  const form=find("form");
  if(signup){
    find("#title").textContent="Create account";
    form.querySelector("button").textContent="Sign up";
    form.elements.password.autocomplete="new-password";
    find("#hint").textContent="Use at least 12 characters. All local accounts share this computer’s match library.";
    find("#switch").href="/login";
    find("#switch").textContent="Already registered? Log in";
  }
  form.onsubmit=async event=>{
    event.preventDefault();
    const button=form.querySelector("button");
    button.disabled=true;
    try {
      const response=await fetch("/auth"+location.pathname,{
        method:"POST",headers:{"Content-Type":"application/json"},
        body:JSON.stringify(Object.fromEntries(new FormData(form)))
      });
      if(response.ok){
        const next=new URL(new URLSearchParams(location.search).get("next")||"/app/",location.origin);
        return location.replace(next.origin===location.origin&&["/app/","/app","/v2/","/tactical/","/tactical"].includes(next.pathname)?next.href:"/app/");
      }
      find("[role=alert]").textContent=(await response.json()).error;
    } catch {
      find("[role=alert]").textContent="Could not reach Match Studio. Please try again.";
    } finally { button.disabled=false; }
  };
  find("dialog").showModal();
  find("dialog").oncancel=()=>location.replace("/");
  form.elements.username.focus();
} else {
  window.addEventListener("pageshow",async()=>{
    const {active}=await (await fetch("/auth/session")).json();
    if(active){
      find("[data-login]").hidden=true;
      document.querySelectorAll("[data-start]").forEach(link=>{
        link.href="/app/";
        link.textContent="Dashboard ↗";
      });
    } else if(find("[data-login]").hidden) location.reload();
  });
}
