export class AnalysisData{
 constructor(){this.pages=new Map();this.pending=new Map();this.match=null;this.overview=null;this.rangeStats=null;this.revision=0}
 async request(url){const r=await fetch(url);if(!r.ok)throw Error("Data unavailable ("+r.status+")");return r.json()}
 async open(id){const revision=++this.revision;this.match=id;this.pages.clear();const overview=await this.request("/api/overview/"+encodeURIComponent(id));if(revision===this.revision){this.overview=overview;this.rangeStats=overview}return overview}
 async page(n){const key=this.match+":"+n;if(this.pages.has(key)){const d=this.pages.get(key);this.pages.delete(key);this.pages.set(key,d);return d}if(this.pending.has(key))return this.pending.get(key);const revision=this.revision,match=this.match;
 const promise=this.request("/api/frames/"+encodeURIComponent(match)+"?page="+n).then(d=>{this.pending.delete(key);if(revision===this.revision){this.pages.set(key,d);while(this.pages.size>6)this.pages.delete(this.pages.keys().next().value)}return d}).catch(e=>{this.pending.delete(key);throw e});this.pending.set(key,promise);return promise}
 async frame(i){const page=await this.page(Math.floor(i/300));return page.frames.find(f=>f.frame===i)}
 cached(i){return this.pages.get(this.match+":"+Math.floor(i/300))?.frames.find(f=>f.frame===i)}
 async stats(start,end){this.rangeStats=await this.request("/api/stats/"+encodeURIComponent(this.match)+"?start="+start+"&end="+end);return this.rangeStats}

 async density(start,end,team,ids,geometry,onProgress=()=>{}){
 const query=new URLSearchParams({start,end,team,players:ids.join(",")});
 const result=await this.request("/api/stats/"+encodeURIComponent(this.match)+"?"+query);
 const bins=new Float64Array(42*28);let count=0;
 for(const t of Object.values(result.spatial.teams)){t.bins.forEach((v,i)=>bins[i]+=v);count+=t.observations}
 onProgress(1);
 return {bins:Array.from(bins),count,tracks:result.tracks.filter(t=>t.average_pitch).map(t=>({id:t.id,team:Object.entries(t.team_counts).sort((a,b)=>b[1]-a[1])[0]?.[0],n:t.inbounds_n,x:t.average_pitch[0],y:t.average_pitch[1],points:t.points||[]})),columns:42,rows:28,start,end}
 }
}
export const data=new AnalysisData();
