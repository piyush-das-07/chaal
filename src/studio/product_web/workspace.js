// One match navigation vocabulary across the existing review and analysis engines.
const root = document.createElement("div");
root.className = "chaal-workspace-nav";
root.setAttribute("aria-label", "CHAAL match workspace");
const modes = [["review","Review"],["analyze","Analyze"],["players","Players"],["teams","Teams"],["corrections","Corrections"],["reports","Reports"]];
root.innerHTML = `<div class="chaal-global"><a class="chaal-wordmark" href="/app/?section=projects">CHAAL</a><a class="chaal-library" href="/app/?section=projects">All matches</a><span class="chaal-match-name">Match workspace</span><a class="chaal-add" href="/app/?section=import">+ Add footage</a></div><nav class="chaal-modes" aria-label="Match workspace modes">${modes.map(([id,label])=>`<a data-mode="${id}" href="#">${label}</a>`).join("")}<details class="chaal-review-tools"><summary>Review tools</summary><div><button data-review-page="clips">Clips & moments</button><button data-review-page="quality">Data quality</button><button data-review-page="exports">Annotations & exports</button><button data-review-page="settings">Review settings</button></div></details></nav>`;
document.body.prepend(root);
const account=document.createElement("details");
account.className="chaal-account";
account.innerHTML='<summary>Workspace</summary><div><a href="/app/?section=settings">Settings</a><a href="/app/?section=research">Help & diagnostics</a><a href="/">CHAAL homepage</a><button type="button">Sign out</button></div>';
root.querySelector(".chaal-global").append(account);
account.querySelector("button").onclick=async()=>{
  const response=await fetch("/auth/logout",{method:"POST",headers:{"Content-Type":"application/json"},body:"{}"});
  if(response.ok)location.href="/";
};
const locationMode = () => location.pathname.startsWith("/v2/") ? "review" : location.pathname.startsWith("/tactical/") ? "analyze" : new URLSearchParams(location.search).get("section");
function selection(){
  const params = new URLSearchParams(location.search);
  if(window.studioV2)return {match:studioV2.state.match||"",frame:studioV2.current?.frame??studioV2.state.frame??0};
  if(window.tactical)return {match:tactical.bundle?.source.provenance.analysis_id||params.get("match")||"",frame:tactical.frame};
  return {match:window.chaal?.project||params.get("match")||"",frame:Number(params.get("frame"))||0};
}
function target(mode){
  const {match,frame} = selection(), params = new URLSearchParams({match,frame});
  if(mode==="review")return "/v2/?"+params;
  if(mode==="analyze")return "/tactical/?"+params;
  params.set("section",mode);return "/app/?"+params;
}
let library=[];
function refresh(){
  const current=locationMode(), chosen=selection(), project=library.find(p=>p.analysis_id===chosen.match);
  const isMatch=modes.some(([id])=>id===current);
  root.querySelector(".chaal-modes").hidden=!isMatch;
  root.querySelector(".chaal-match-name").textContent=isMatch?(project?.title||chosen.match||"Choose a match"):"Your match library";
  root.querySelector(".chaal-library").setAttribute("aria-current",current==="projects"?"page":"false");
  for(const a of root.querySelectorAll("[data-mode]")){
    a.href=target(a.dataset.mode);
    if(a.dataset.mode===current)a.setAttribute("aria-current","page");else a.removeAttribute("aria-current");
  }
  root.querySelector(".chaal-review-tools").hidden=current!=="review";
}
for(const a of root.querySelectorAll("[data-mode]"))a.onclick=event=>{
  const mode=a.dataset.mode;
  a.href=target(mode);document.querySelector("video")?.pause();
  if(mode==="review"&&window.studioV2){event.preventDefault();studioV2.goto("studio");}
  else if(mode===locationMode())event.preventDefault();
};
for(const b of root.querySelectorAll("[data-review-page]"))b.onclick=()=>{window.studioV2?.goto(b.dataset.reviewPage);b.closest("details").open=false;};
window.addEventListener("chaal:navigation",refresh);
document.querySelector("#match")?.addEventListener("change",()=>setTimeout(refresh,0));
document.querySelector("#project")?.addEventListener("change",()=>setTimeout(refresh,0));
try{const response=await fetch("/api/product/library");if(response.ok)library=(await response.json()).projects;}catch{}
refresh();
