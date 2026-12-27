export const initial={match:null,frame:0,selected:[],team:"",lens:"structure",page:"studio",layout:"balanced",preset:"Analyst",visual:"Clean",interval:null,zoom:1,pitchZoom:1,opacity:.8,density:1,playing:false,speed:1,overlay:true,pinned:[],sidebar:true,inspector:true,tool:"select",ink:"#FFFFFF",annotationId:null,rangeMode:false};
export class Store extends EventTarget{
 constructor(){super();this.value={...initial};this.revision=0}
 set(patch){Object.assign(this.value,patch);this.revision++;this.dispatchEvent(new CustomEvent("change",{detail:patch}))}
 select(id,multiple=false){let ids=this.value.selected;this.set({selected:multiple?(ids.includes(id)?ids.filter(x=>x!==id):[...ids,id]):[id]})}
}
export const store=new Store();
export const $=id=>document.getElementById(id);
export const time=(frame,fps=30)=>{const seconds=Math.max(0,frame/fps);return Math.floor(seconds/60)+":"+Math.floor(seconds%60).toString().padStart(2,"0")+"."+Math.floor(seconds%1*10)};
export const escapeHTML=s=>String(s??"").replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
export function download(name,data){const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:"application/json"}));a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000)}

