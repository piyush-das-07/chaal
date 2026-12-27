import {structure,smoothGrid} from "./analytics.js";
export const palette={TEAM_1:"#A78BFA",TEAM_2:"#34D399",REFEREE:"#FBBF24",UNKNOWN:"#94A3B8"};
export const color=p=>p.role==="REFEREE"?palette.REFEREE:palette[p.team]||palette.UNKNOWN;
export function geometry(meta){const d=meta.dimensions_metres||{};return {length:d.length||d.length_metres||(meta.sport==="futsal"?40:105),width:d.width||d.width_metres||(meta.sport==="futsal"?20:68),sport:meta.sport||"football"}}
export class PitchRenderer{
 constructor(canvas){this.canvas=canvas;this.targets=[];this.paths=[];this.last={};this.samples=[]}
 transform(g,zoom){const W=this.canvas.width,H=this.canvas.height,scale=Math.min((W-72)/g.length,(H-58)/g.width)*zoom;return{x:W/2,y:H/2,s:scale}}
 point(p,g,zoom=1){const t=this.transform(g,zoom);return [t.x+p.x*t.s,t.y+p.y*t.s]}
 inverse(x,y,g,zoom=1){const t=this.transform(g,zoom);return{x:(x-t.x)/t.s,y:(y-t.y)/t.s}}
 draw(frame,state,g,density){
 const c=this.canvas,ctx=c.getContext("2d");ctx.clearRect(0,0,c.width,c.height);ctx.fillStyle="#0d211d";ctx.fillRect(0,0,c.width,c.height);const t=this.transform(g,state.pitchZoom);
 ctx.save();ctx.translate(t.x,t.y);ctx.scale(t.s,t.s);ctx.lineWidth=1.1/t.s;ctx.strokeStyle="#73978b";
 const L=g.length/2,W=g.width/2;
 const rect=(x,y,w,h)=>ctx.strokeRect(x,y,w,h),circle=(x,y,r)=>{ctx.beginPath();ctx.arc(x,y,r,0,7);ctx.stroke()};
 rect(-L,-W,g.length,g.width);ctx.beginPath();ctx.moveTo(0,-W);ctx.lineTo(0,W);ctx.stroke();circle(0,0,g.sport==="futsal"?3:9.15);
 for(const sign of [-1,1]){
 const x=sign*L;
 if(g.sport==="football"){rect(sign<0?-L:L-16.5,-20.16,16.5,40.32);rect(sign<0?-L:L-5.5,-9.16,5.5,18.32);circle(x-sign*11,0,.2);
 ctx.beginPath();const a=Math.acos((16.5-11)/9.15);if(sign<0)ctx.arc(x+11,0,9.15,-a,a);else ctx.arc(x-11,0,9.15,Math.PI-a,Math.PI+a);ctx.stroke();
 rect(sign<0?-L-1.5:L,-3.66,1.5,7.32);
 }else{
 // Futsal penalty area uses two six-metre quarter circles, joined parallel to goal line.
 ctx.beginPath();if(sign<0){ctx.arc(x,-1.5,6,-Math.PI/2,0);ctx.lineTo(x+6,1.5);ctx.arc(x,1.5,6,0,Math.PI/2)}else{ctx.arc(x,1.5,6,Math.PI/2,Math.PI);ctx.lineTo(x-6,-1.5);ctx.arc(x,-1.5,6,Math.PI,Math.PI*1.5)}ctx.stroke();
 circle(x-sign*6,0,.12);circle(x-sign*10,0,.12);rect(sign<0?-L-1:L,-1.5,1,3);
 }
 for(const sy of [-1,1]){ctx.beginPath();const r=g.sport==="futsal"?.25:1;ctx.arc(x,sy*W,r,0,7);ctx.stroke()}
 }
 circle(0,0,.15);ctx.restore();
 if(density&&state.lens==="space"){const grid=smoothGrid(density.bins,density.columns,density.rows),max=Math.max(...grid)||1,heat=document.createElement("canvas");heat.width=density.columns;heat.height=density.rows;const hc=heat.getContext("2d"),pixels=hc.createImageData(heat.width,heat.height);
 grid.forEach((v,i)=>{const n=Math.min(1,v/max*state.density);pixels.data[i*4]=80+175*n;pixels.data[i*4+1]=80+100*(1-n);pixels.data[i*4+2]=225;pixels.data[i*4+3]=n>0.03?Math.min(.85,n*.9)*255:0});hc.putImageData(pixels,0,0);ctx.save();ctx.globalAlpha=state.opacity;ctx.imageSmoothingEnabled=true;ctx.drawImage(heat,t.x-L*t.s,t.y-W*t.s,g.length*t.s,g.width*t.s);ctx.restore()}
 this.paths=[];
 const players=(frame?.players||[]).filter(p=>(!state.team||p.team===state.team)&&p.pitch&&Number.isFinite(p.pitch.x)&&Number.isFinite(p.pitch.y)&&Math.abs(p.pitch.x)<=L&&Math.abs(p.pitch.y)<=W);
 if(state.lens==="motion"&&density){ctx.save();ctx.globalAlpha=state.opacity;this.paths=[];for(const tr of density.tracks){ctx.strokeStyle=palette[tr.team]||palette.UNKNOWN;ctx.lineWidth=1.6;ctx.beginPath();let old=null;for(const p of tr.points){const[x,y]=this.point(p,g,state.pitchZoom);if(old&&p.frame-old.frame<=3)ctx.lineTo(x,y);else ctx.moveTo(x,y);old=p;this.paths.push({x,y,frame:p.frame})}ctx.stroke();const[x,y]=this.point(tr,g,state.pitchZoom);ctx.fillStyle=ctx.strokeStyle;ctx.fillRect(x-4,y-4,8,8)}ctx.restore()}
 if(state.lens==="structure"){ctx.save();ctx.globalAlpha=state.opacity;for(const q of structure(players)){ctx.fillStyle=(palette[q.team]||palette.UNKNOWN)+"20";ctx.strokeStyle=palette[q.team]||palette.UNKNOWN;ctx.beginPath();q.polygon.forEach(([x,y],i)=>{const p=this.point({x,y},g,state.pitchZoom);if(i)ctx.lineTo(...p);else ctx.moveTo(...p)});ctx.closePath();ctx.fill();ctx.stroke();const[x,y]=this.point(q,g,state.pitchZoom);ctx.strokeStyle="white";ctx.strokeRect(x-3,y-3,6,6)}ctx.restore()}
 this.targets=[];for(const p of players){const[x,y]=this.point(p.pitch,g,state.pitchZoom);ctx.fillStyle=color(p);ctx.beginPath();ctx.arc(x,y,5,0,7);ctx.fill();if(state.selected.includes(p.original_track_id)){ctx.strokeStyle="white";ctx.lineWidth=2;ctx.beginPath();ctx.arc(x,y,9,0,7);ctx.stroke()}this.targets.push({x,y,id:p.original_track_id})}
 ctx.fillStyle="#9cb7ac";ctx.font="11px Segoe UI";ctx.fillText(g.length+" × "+g.width+" m · "+g.sport+" · saved estimated positions",14,c.height-10);
 this.canvas.dataset.frame=frame?.frame??"";
 }
}

