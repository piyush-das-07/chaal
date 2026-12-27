import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from experiments.ustad_preview import subset, template


def team():
    return {
        "available": True,
        "visible_players": 3,
        "points": [[0, 0], [3, 4], [5, 10]],
        "depth_metres": 5,
        "width_metres": 10,
        "track_ids": [1, 2, 3],
    }


def test_minimal_geometry():
    assert subset(team()) == {"points": team()["points"]}
    for fields in ({"available": False}, {"visible_players": 11}):
        assert "points" not in subset(team() | fields)


@pytest.mark.parametrize(
    "fields",
    [
        {"width_metres": 9},
        {"track_ids": [1, 1, 2]},
        {"points": [[0, 0], [3, 4], [5, float("nan")]]},
    ],
)
def test_reject_invalid(fields):
    with pytest.raises(ValueError):
        subset(team() | fields)


@pytest.mark.skipif(os.getenv("USTAD_BROWSER_TEST") != "1", reason="Opt-in Chrome test")
def test_conversation(tmp_path):
    chrome = shutil.which("chrome") or shutil.which(
        "chrome.exe", path=r"C:\Program Files\Google\Chrome\Application"
    )
    if not chrome:
        pytest.skip("Chrome not available")
    good = subset(team())
    other = {"points": [[0, 1], [3, 2], [4, 5]]}
    clip = {
        "sha": "test",
        "frames": [
            {"time": 0, "teams": [good, other]},
            {"time": 1, "teams": [{"reason": "Missing"}, other]},
        ],
    }
    html = template().replace(
        "__DATA__", json.dumps({"psg_inter": clip, "project2": clip})
    )
    checks = """
    function check(value){if(!value)throw Error('failed')}
    function reply(s){ask(s);return $('chat').lastChild.textContent}
    check(reply('which team is wider?').includes('6.0 m wider'));
    check(reply('What about the other team?').includes('4.0 m across'));
    check(reply('why?').includes('1.0 m'));
    check(reply('squeeze inside').includes('3.2 m'));
    const link=$('chat').lastChild.querySelector('button');
    $('next').click();
    check(reply('Team 1 width').includes('Missing'));
    link.click();check(bar.value==='0' && $('mode').textContent.includes('WHAT IF'));
    check(reply('who has possession?').includes('cannot establish'));
    check(reply('width frame 8').includes('slider'));
    reply('<img src=x>');check(!document.querySelector('img'));
    clip.value='project2';selectClip();check($('chat').children.length===1);
    """
    panel = Path("src/studio/web_v2/ustad.js").read_text(encoding="utf8")
    checks += (
        Path("src/studio/web_v2/sequenceQuestions.js")
        .read_text(encoding="utf8")
        .replace("export function ", "function ")
    )
    checks += (
        Path("src/studio/web_v2/tactical.js")
        .read_text(encoding="utf8")
        .replace('import {inspectSeries} from "./sequenceQuestions.js";', "")
        .replace("export function ", "function ")
    )
    checks += (
        panel.replace('import {readShape} from "./shapeConversation.js";', "")
        .replace('import {coaching,reviewShape} from "./tactical.js";', "")
        .replace('import {sequenceRequest} from "./sequenceQuestions.js";', "")
        .replace(
            'import {palette} from "./pitch.js";',
            'const palette={TEAM_1:"purple",TEAM_2:"green"};',
        )
        .replace("export function mountUstad", "function mountUstad")
    )
    checks += """
    document.body.innerHTML='<button id="toggleUstad"></button><button id="toggleInspector"></button><div id="workspace"></div>';
    let sought=null,paused=false;
    const fixture={frame:12,timestamp:0.4,calibration:{available:true},players:[]};
    for(const [i,t] of data.project2.frames[0].teams.entries()){
      t.points.forEach(([x,y],j)=>fixture.players.push({pitch:{x,y},team:'TEAM_'+(i+1),
        role:'OUTFIELD_PLAYER',original_track_id:10*i+j}));
    }
    const ui=mountUstad({state:{frame:12,match:"demo"},seek:n=>sought=n,pause:()=>paused=true,
      getGeometry:()=>({sport:"football",length:105,width:68}),getFrame:()=>fixture,open:true,
      getCount:()=>500,getFps:()=>30,readFrame:n=>({...fixture,frame:n,cut:false,timestamp:n/30})});
    const side=document.getElementById("ustad"), buttons=side.querySelectorAll(".u-prompts button");
    buttons[0].click();
    check(paused && side.textContent.includes("Team A is 6.0 m wider"));
    side.querySelector(".u-log button").click();check(sought===12);
    buttons[4].click();check(side.querySelector("canvas"));
    const geo={length:105,width:68};
    const after={...fixture,cut:false,frame:13,timestamp:13/30,players:[...fixture.players].reverse()};
    after.players.push({...fixture.players[0],original_track_id:99,pitch:{x:0,y:32}});
    const review=reviewShape([fixture,after],geo,groups);
    check(review.includes("3 continuous tracks, 1 excluded") && review.includes("10.0 → 10.0"));
    check(reviewShape([fixture,{...after,cut:true}],geo,groups).includes("one shot"));
    check(reviewShape([fixture,{...after,frame:14}],geo,groups).includes("one shot"));
    check(reviewShape([fixture,{...after,players:after.players.slice(0,5)}],geo,groups).includes("Too few"));
    const menu=side.querySelector("select");
    const choose=i=>{menu.selectedIndex=i;menu.onchange()};
    choose(2);check(side.querySelector("a").href.includes("counter-pressing"));
    choose(6);check(side.textContent.includes("delaying"));
    choose(3);choose(5);check(side.textContent.includes("highest outlet"));
    choose(4);check(side.textContent.includes("short relay"));
    choose(1);
    await Promise.resolve();await Promise.resolve();
    check(side.textContent.includes("13 frames") && side.textContent.includes("Constant"));
    check(side.querySelectorAll("canvas").length===3);
    const req=sequenceRequest("Team A frames 0–60");
    check(req.range[1]===60 && req.team===0 && req.metric==="width");
    check(sequenceRequest("What about depth?",req).metric==="depth");
    check(sequenceRequest("other team",req).team===1);
    check(sequenceRequest("Who stretched it?",req).explain);
    check(sequenceRequest("selected player",req,[]).error);
    check(sequenceRequest("selected player",req,[2]).track===2);
    check(sequenceRequest("Did #2 score?",req).error);
    check(sequenceRequest("Team C frames 0-60").error);
    const sample=[[[0,0],[3,4],[3,8]],[[0,0],[3,4],[3,12]]];
    const inspect=opt=>inspectSeries("A",[1,2,3],sample,opt);
    check(inspect({metric:"width",explain:true}).detail.includes("Without #3"));
    check(inspect({metric:"depth"}).values.join()==="3,3");
    check(Math.abs(inspect({metric:"spacing"}).values[0]-13/3)<1e-6);
    check(inspect({track:2}).values.join()==="4,5");
    check(inspect({track:7})===null);
    const mixed=inspectSeries("A",[1,2,3],[sample[0],[[0,0],[2,4],[2,12]]],{metric:"width",debrief:true});
    check(mixed.detail.includes("measures disagree"));
    check(sequenceRequest("Did they get more compact?",req).debrief);
    const askPanel=async q=>{
      side.querySelector("input").value=q;
      side.querySelector("form").requestSubmit();
      await Promise.resolve();await Promise.resolve();
      return side.querySelector(".u-log").lastChild.textContent;
    };
    check((await askPanel("Team A frames 5 to 15")).includes("11 frames"));
    check((await askPanel("What about depth?")).includes("F5–15"));
    check((await askPanel("Track #1")).includes("Nearest group member"));
    check((await askPanel("frames 0-499")).includes("5 seconds"));
    check((await askPanel("frames 490-500")).includes("5 seconds"));
    choose(1);
    ui.reset();check(!side.querySelector("canvas"));
    await Promise.resolve();await Promise.resolve();
    check(!side.textContent.includes("13 frames") && !side.querySelector("a"));
    fixture.calibration.available=false;buttons[0].click();
    check(side.textContent.includes("mapped football frame"));
    document.getElementById("toggleUstad").click();check(side.hidden);
    document.body.textContent='passed-ustad';
    """
    path = tmp_path / "check.html"
    path.write_text(
        html.replace("</script>", "(async()=>{\n" + checks + "\n})();</script>"),
        encoding="utf8",
    )
    result = subprocess.run(
        [
            chrome,
            "--headless",
            "--disable-gpu",
            "--disable-background-networking",
            "--no-first-run",
            "--disable-sync",
            "--disable-extensions",
            f"--user-data-dir={tmp_path / 'profile'}",
            "--dump-dom",
            path.as_uri(),
        ],
        capture_output=True,
        check=True,
        timeout=30,
    )
    assert b">passed-ustad</body>" in b"".join(result.stdout.split())
