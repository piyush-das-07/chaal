"""Build a local, offline manual-landmark workflow without generated truth."""

import argparse
import json
from pathlib import Path


def build(pack):
    manifest = json.loads((pack / "review_manifest.json").read_bytes())
    payload = json.dumps(manifest).replace("</", r"<\/")
    html = r"""<!doctype html><html lang="en"><meta charset="utf-8"><title>CHAAL calibration review</title>
<style>
body{margin:24px;background:#09090f;color:#f4f4f5;font:16px/1.5 "Segoe UI",sans-serif}
header,.tools{display:flex;gap:16px;align-items:center;flex-wrap:wrap}h1{font-size:24px}
button,input,select{font:inherit;background:#221a31;color:white;border:1px solid #645080;padding:8px}
button{cursor:pointer}#surface{overflow:auto;max-height:70vh;border:1px solid #65507b;margin-top:18px}
canvas{display:block}label{display:flex;gap:8px;align-items:center}#state{color:#c4b5fd}
</style>
<h1>Independent calibration landmarks</h1>
<p>Use visible pitch markings in the source image. No candidate geometry is shown. Leave uncertain or invisible points unlabelled.
The current acceptance checks need four distinct evaluation points spread across the image. This tool never fills missing coordinates.</p>
<header><label>Frame<select id="frame"></select></label><label>Landmark<select id="name"></select></label>
<label>Reviewer<input id="reviewer" autocomplete="off"></label><label>Zoom<select id="zoom"><option>50</option><option>75</option><option selected>100</option><option>150</option><option>200</option></select>%</label></header>
<div class="tools"><button id="add">Add clicked point as confirmed</button><button id="remove">Remove last point</button>
<label><input type="checkbox" id="confirmed">I verified this frame's measurements</label><button id="save">Export separate review JSON</button></div>
<p id="state" role="status"></p><div id="surface"><canvas id="image"></canvas></div><pre id="points"></pre>
<script>
const data=__PAYLOAD__, $=id=>document.getElementById(id),canvas=$("image"),ctx=canvas.getContext("2d");
let current=0,pending=null,img=new Image();
data.frames.forEach((f,i)=>$("frame").add(new Option(f.clip+" / "+f.frame+(f.cut?" / CUT":""),i)));
function render(){
 const f=data.frames[current];ctx.clearRect(0,0,canvas.width,canvas.height);ctx.drawImage(img,0,0);
 ctx.strokeStyle="#c4b5fd";ctx.fillStyle="#ffffff";ctx.font="18px Segoe UI";
 for(const p of f.points){const[x,y]=p.image;ctx.beginPath();ctx.arc(x,y,7,0,7);ctx.stroke();ctx.fillText(p.name,x+10,y-10)}
 if(pending){ctx.strokeStyle="#fbbf24";ctx.strokeRect(pending[0]-8,pending[1]-8,16,16)}
 $("points").textContent=f.points.map(p=>p.name+" "+p.image.map(v=>v.toFixed(2)).join(", ")).join("\n");
 $("state").textContent=f.clip+" frame "+f.frame+" / "+f.points.length+" evaluation points / "+(f.confirmed?"confirmed by "+f.reviewer:"pending");
}
function load(){
 const f=data.frames[current];pending=null;
 $("name").replaceChildren(...Object.keys(f.landmarks).map(n=>new Option(n,n)));
 $("confirmed").checked=f.confirmed;$("reviewer").value=f.reviewer;
 img.onload=()=>{canvas.width=img.naturalWidth;canvas.height=img.naturalHeight;size();render()};img.src=f.image;
}
function size(){canvas.style.width=(canvas.width*Number($("zoom").value)/100)+"px"}
canvas.onclick=e=>{const r=canvas.getBoundingClientRect();pending=[(e.clientX-r.left)*canvas.width/r.width,(e.clientY-r.top)*canvas.height/r.height];render()};
$("add").onclick=()=>{
 if(!pending)return;
 const f=data.frames[current],name=$("name").value;
 if(f.points.some(p=>p.name===name)){alert("Remove the existing point before replacing this landmark.");return}
 f.points.push({name,annotation_id:f.clip+":"+f.frame+":"+name,usage:"evaluation",confirmed:true,image:pending,pitch:f.landmarks[name]});
 f.confirmed=false;$("confirmed").checked=false;pending=null;render();
};
$("remove").onclick=()=>{const f=data.frames[current];f.points.pop();f.confirmed=false;$("confirmed").checked=false;render()};
$("confirmed").onchange=()=>{
 const f=data.frames[current];
 if($("confirmed").checked&&(!$("reviewer").value.trim()||f.points.length<4)){alert("Enter your reviewer name and at least four visible points.");$("confirmed").checked=false}
 f.confirmed=$("confirmed").checked;f.reviewer=$("reviewer").value.trim();render();
};
$("reviewer").onchange=()=>{data.frames[current].reviewer=$("reviewer").value.trim();data.frames[current].confirmed=false;$("confirmed").checked=false;render()};
$("frame").onchange=()=>{current=Number($("frame").value);load()};$("zoom").onchange=size;
$("save").onclick=()=>{const blob=new Blob([JSON.stringify(data,null,2)],{type:"application/json"}),a=document.createElement("a");a.href=URL.createObjectURL(blob);a.download="calibration_review.json";a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)};
load();
</script></html>"""
    (pack / "review.html").write_text(
        html.replace("__PAYLOAD__", payload), encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path)
    build(parser.parse_args().pack)
