import {download} from "./state.js";
export class AnalystNotes{
 constructor(){this.match=null;this.drawings=[];this.redo=[];this.moments=[];this.clips=[]}
 open(id){this.match=id;try{const d=JSON.parse(localStorage.getItem("football-ai:v2:notes:"+id)||"{}");this.drawings=d.drawings||[];this.moments=d.moments||[];this.clips=d.clips||[]}catch{this.drawings=[];this.moments=[];this.clips=[]}this.redo=[]}
 save(){localStorage.setItem("football-ai:v2:notes:"+this.match,JSON.stringify({version:1,analysis_id:this.match,drawings:this.drawings,moments:this.moments,clips:this.clips}))}
 add(d){this.drawings.push({...d,id:crypto.randomUUID(),created:new Date().toISOString()});this.redo=[];this.save()}
 undo(){const d=this.drawings.pop();if(d)this.redo.push(d);this.save()}
 redoOne(){const d=this.redo.pop();if(d)this.drawings.push(d);this.save()}
 remove(id){const i=this.drawings.findIndex(d=>d.id===id);if(i>=0)this.drawings.splice(i,1);this.save()}
 export(){download(this.match+"-analyst-notes.json",{version:1,analysis_id:this.match,drawings:this.drawings,moments:this.moments,clips:this.clips,provenance:"Human analyst annotations; separate from automatic model outputs"})}
 visible(frame,target){return this.drawings.filter(d=>d.target===target&&(d.range?frame>=d.range[0]&&frame<=d.range[1]:d.frame===frame))}
 render(ctx,frame,target,transform=point=>point,selected=null){
 for(const d of this.visible(frame,target)){const a=transform({x:d.x,y:d.y}),b=transform({x:d.u,y:d.v});ctx.save();ctx.strokeStyle=d.ink;ctx.fillStyle=d.ink;ctx.lineWidth=target==="video"?4:2;
 if(d.id===selected){ctx.shadowColor="white";ctx.shadowBlur=6}
 const angle=Math.atan2(b.y-a.y,b.x-a.x),size=target==="video"?18:12;
 ctx.beginPath();ctx.moveTo(a.x,a.y);
 if(d.tool==="circle"){ctx.arc(a.x,a.y,Math.hypot(b.x-a.x,b.y-a.y),0,Math.PI*2);ctx.stroke()}
 else if(d.tool==="region"){ctx.fillStyle=d.ink+"35";ctx.fillRect(a.x,a.y,b.x-a.x,b.y-a.y);ctx.strokeRect(a.x,a.y,b.x-a.x,b.y-a.y)}
 else if(d.tool==="text"){ctx.font=(target==="video"?30:15)+"px Segoe UI";ctx.strokeStyle="#09090f";ctx.lineWidth=3;ctx.strokeText(d.text,a.x,a.y);ctx.fillText(d.text,a.x,a.y)}
 else{if(d.tool==="curve")ctx.quadraticCurveTo((a.x+b.x)/2-(b.y-a.y)*.22,(a.y+b.y)/2+(b.x-a.x)*.22,b.x,b.y);else ctx.lineTo(b.x,b.y);ctx.stroke();
 if(["arrow","curve"].includes(d.tool)){ctx.beginPath();ctx.moveTo(b.x,b.y);ctx.lineTo(b.x-size*Math.cos(angle-.4),b.y-size*Math.sin(angle-.4));ctx.moveTo(b.x,b.y);ctx.lineTo(b.x-size*Math.cos(angle+.4),b.y-size*Math.sin(angle+.4));ctx.stroke()}}
 ctx.restore();
 }}
 hit(x,y,frame,target,transform=point=>point){return this.visible(frame,target).map(d=>{const a=transform({x:d.x,y:d.y}),b=transform({x:d.u,y:d.v});return{d,distance:Math.min(Math.hypot(x-a.x,y-a.y),Math.hypot(x-(a.x+b.x)/2,y-(a.y+b.y)/2),Math.hypot(x-b.x,y-b.y))}}).sort((a,b)=>a.distance-b.distance).find(v=>v.distance<(target==="video"?70:30))?.d.id||null}
}
export async function editor(title,fields,values={}){
 const dialog=document.getElementById("editor"),body=document.getElementById("editorFields");document.getElementById("editorTitle").textContent=title;body.replaceChildren();
 for(const[key,label,type="text"]of fields){const item=document.createElement("label");item.className="field-label";item.textContent=label;const input=document.createElement(type==="textarea"?"textarea":"input");input.name=key;if(type!=="textarea")input.type=type;if(type==="number"){input.step=".1";input.min="0"}input.value=values[key]??"";item.append(input);body.append(item)}
 return new Promise(resolve=>{dialog.addEventListener("close",()=>{if(dialog.returnValue!=="save"){resolve(null);return}resolve(Object.fromEntries(fields.map(([key])=>[key,body.querySelector('[name="'+key+'"]').value])))},{once:true});dialog.returnValue="cancel";dialog.showModal()})
}
