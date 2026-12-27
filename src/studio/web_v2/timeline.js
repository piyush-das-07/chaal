import {time} from "./state.js";
export class Timeline{
 constructor(canvas,store,seek,range){this.c=canvas;this.store=store;this.seek=seek;this.range=range;this.meta=null;this.overview=null;this.notes={clips:[],moments:[]};this.start=0;this.zoom=1;this.drag=null;
 canvas.onpointerdown=e=>{if(!this.meta)return;const f=this.at(e);this.drag={start:f,range:e.shiftKey||document.getElementById("rangeSelect").checked};canvas.setPointerCapture(e.pointerId);if(!this.drag.range)this.seek(f)};
 canvas.onpointermove=e=>{if(!this.drag)return;const f=this.at(e);if(this.drag.range){this.preview=[Math.min(f,this.drag.start),Math.max(f,this.drag.start)];this.draw()}else this.seek(f)};
 canvas.onpointerup=e=>{if(!this.drag)return;if(this.drag.range){this.range([Math.min(this.drag.start,this.at(e)),Math.max(this.drag.start,this.at(e))]);this.preview=null}this.drag=null;this.draw()};
 canvas.onwheel=e=>{e.preventDefault();if(!this.meta)return;if(e.ctrlKey)this.changeZoom(e.deltaY<0?2:.5);else{this.start=Math.max(0,Math.min(this.meta.frame_count-this.span(),this.start+e.deltaY*this.span()/1500));this.draw()}};
 }
 open(overview){this.overview=overview;this.meta=overview.metadata;this.start=0;this.zoom=1;this.draw()}
 span(){return Math.max(30,(this.meta?.frame_count||1)/this.zoom)}
 at(e){const r=this.c.getBoundingClientRect(),x=(e.clientX-r.left)/r.width*this.c.width;return Math.max(0,Math.min(this.meta.frame_count-1,Math.round(this.start+(x-92)/(this.c.width-108)*this.span())))}
 changeZoom(factor){if(!this.meta)return;this.zoom=Math.max(1,Math.min(64,this.zoom*factor));this.start=Math.max(0,Math.min(this.meta.frame_count-this.span(),this.store.value.frame-this.span()/2));this.draw()}
 draw(){if(!this.meta)return;const ctx=this.c.getContext("2d"),W=this.c.width,H=this.c.height,span=this.span(),state=this.store.value;
 ctx.clearRect(0,0,W,H);ctx.fillStyle="#111119";ctx.fillRect(0,0,W,H);const X=f=>92+(f-this.start)/span*(W-108);
 ctx.font="10px Segoe UI";const labels=["Mapping","Ball observed","Tracking risk","Analyst notes"];
 labels.forEach((s,i)=>{ctx.fillStyle="#a39bac";ctx.fillText(s,3,44+i*24);ctx.fillStyle="#1d1b27";ctx.fillRect(92,32+i*24,W-108,16)});
 const step=Math.max(1,Math.round(span/this.meta.fps/9));ctx.fillStyle="#827b91";
 for(let sec=Math.ceil(this.start/this.meta.fps/step)*step;sec*this.meta.fps<this.start+span;sec+=step){const x=X(sec*this.meta.fps);ctx.fillText(time(sec*this.meta.fps,this.meta.fps),x,17);ctx.strokeStyle="#292532";ctx.beginPath();ctx.moveTo(x,24);ctx.lineTo(x,H);ctx.stroke()}
 ctx.save();ctx.beginPath();ctx.rect(92,25,W-108,H-25);ctx.clip();
 for(const b of this.overview.timeline){const x=X(b.start_frame),w=Math.max(1,X(b.end_frame+1)-x);if(x+w<92||x>W)continue;
 for(const [i,value,color]of [[0,b.calibrated_frames/Math.max(1,b.frames),"#34d399"],[1,b.ball_frames/Math.max(1,b.frames),"#a78bfa"],[2,b.uncertain_player_observations/Math.max(1,b.observations),"#fbbf24"]]){ctx.globalAlpha=.15+.75*value;ctx.fillStyle=color;if(value>0)ctx.fillRect(x,32+i*24,w,16)}
 ctx.globalAlpha=1;for(const f of b.cuts){ctx.fillStyle="white";ctx.fillRect(X(f),31,1,66)}
 }
 for(const m of this.notes.moments){ctx.fillStyle="#c4b5fd";ctx.beginPath();ctx.moveTo(X(m.frame),104);ctx.lineTo(X(m.frame)+4,111);ctx.lineTo(X(m.frame),118);ctx.lineTo(X(m.frame)-4,111);ctx.fill()}
 for(const c of this.notes.clips){ctx.fillStyle="#34d39966";ctx.fillRect(X(c.start),105,Math.max(3,X(c.end)-X(c.start)),10)}
 const interval=this.preview||state.interval;if(interval){ctx.fillStyle="#a78bfa25";ctx.fillRect(X(interval[0]),24,X(interval[1]+1)-X(interval[0]),H-24);ctx.strokeStyle="#b89be8";ctx.strokeRect(X(interval[0]),25,X(interval[1]+1)-X(interval[0]),H-26)}
 const x=X(state.frame);ctx.fillStyle="#f4f4f5";ctx.fillRect(x,23,1.3,H-23);ctx.beginPath();ctx.moveTo(x-4,22);ctx.lineTo(x+4,22);ctx.lineTo(x,29);ctx.fill();ctx.restore();
 this.c.dataset.frame=state.frame;
 }
}
