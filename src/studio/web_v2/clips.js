// Upload only to the local Studio. Starting analysis requires a separate click.
export function connectClips($,open){
  const dialog=$("uploadDialog"),file=$("uploadFile"),sport=$("uploadSport");
  const inspect=$("inspectUpload"),start=$("startClip"),status=$("uploadState");
  const bar=$("uploadProgress"),detail=$("uploadResult"),pending="chaal.studio.pending";
  let upload=null, busy=false, completed=null;
  function lock(value){
    busy=value;
    file.disabled=sport.disabled=inspect.disabled=start.disabled=value;
    bar.hidden=!value;
    $("openUpload").textContent=value?"Processing…":completed?"Open result":"Add clip";
  }
  function reset(){
    upload=completed=null;status.textContent=detail.textContent="";
    start.hidden=true;start.textContent="Run analysis";lock(false);
  }
  function fail(error){
    status.textContent=error.message;lock(false);
  }
  async function request(id,run=false){
    const r=await fetch("/api/jobs/"+id,run?{method:"POST",headers:{"X-Studio-Action":"analyse"}}:{cache:"no-store"});
    const result=await r.json();
    if(!r.ok)throw Error(result.error||"Cannot read job");
    return result;
  }
  async function show(){
    const result=completed;
    if(!Array.from($("match").options).some(o=>o.value===result.analysis_id))
      $("match").add(new Option(result.title,result.analysis_id));
    $("match").value=result.analysis_id;
    await open(result.analysis_id);
    dialog.close();reset();file.value="";
  }
  async function watch(id,run){
    lock(true);bar.removeAttribute("value");
    status.textContent="Checking local analysis…";
    try{
      let job=await request(id,run);
      localStorage.setItem(pending,id);
      const began=Date.now();
      while(job.status==="running"){
        status.textContent="Analysing "+job.frames+" frames locally · "+Math.floor((Date.now()-began)/1000)+" s. You can close this panel.";
        await new Promise(resolve=>setTimeout(resolve,2000));
        job=await request(id);
      }
      localStorage.removeItem(pending);
      if(job.status!=="complete")throw Error(job.error||"Analysis stopped");
      completed=job;lock(false);
      start.hidden=false;start.textContent="Open result";status.textContent="Analysis complete";
      if(dialog.open)await show();
    }catch(e){fail(e)}
  }
  $("openUpload").onclick=()=>dialog.showModal();
  file.onchange=sport.onchange=reset;
  inspect.onclick=()=>{
    if(busy)return;
    reset();
    const source=file.files[0];
    if(!source?.size||source.size>2*1024**3||!/[.](mp4|webm)$/i.test(source.name))
      return fail(Error("Choose a playable MP4 or WebM up to 2 GB."));
    lock(true);bar.max=source.size;bar.value=0;status.textContent="Uploading locally…";
    const xhr=new XMLHttpRequest();
    xhr.open("POST","/api/uploads?"+new URLSearchParams({sport:sport.value}));
    xhr.setRequestHeader("X-File-Name",encodeURIComponent(source.name));
    xhr.upload.onprogress=e=>{bar.value=e.loaded};
    xhr.upload.onload=()=>{status.textContent="Inspecting video…";bar.removeAttribute("value")};
    xhr.onerror=()=>fail(Error("Upload interrupted. Check the local server."));
    xhr.onload=()=>{
      lock(false);
      try{
        const result=JSON.parse(xhr.responseText);
        if(xhr.status!==201)throw Error(result.error||"Upload failed");
        const p=result.preflight,m=p.metadata;
        detail.textContent=[result.filename,m.width+" × "+m.height+" · "+m.frame_count+" frames · "+p.duration_nominal_seconds.toFixed(1)+" s",...p.warnings].join("\n");
        if(!p.can_attempt||m.frame_count>9000)throw Error("Choose a decodable clip of up to 9,000 frames.");
        upload=result.upload_id;start.hidden=false;
        status.textContent="Ready to analyse · "+(result.sport==="football"?"Players, roles, teams, ball and experimental pitch mapping":"Experimental futsal · no automatic mapping");
      }catch(e){fail(e)}
    };
    xhr.send(source);
  };
  start.onclick=()=>{if(completed)show().catch(fail);else if(upload&&!busy)watch(upload,true)};
  const id=localStorage.getItem(pending);
  if(id&&/^[0-9a-f]{32}$/.test(id))watch(id,false);
}
