"""Build one offline listening page per listener, and merge the saved answers into the panel exports.

Build:  python 04_src/15_listening_pages.py --build
  Writes 02_data/listening/sessions/<listener>.html, one page per listener in the Panel D and Panel M plans.
  Each page shows the information and consent page (text from 07_docs/instruments/listening_page_text.json,
  word for word as file 07), background bands, 5 calibration clips, then the planned clips in order.
  Panel D: play each clip at most twice, type what you hear (buttons for ɛ and ɔ).
  Panel M: rate each clip on the ITU-T P.800 five-point scale (labels from the text file).
  When the listener finishes, the page saves <listener>.csv to the laptop's Downloads folder.
  The page works offline in any browser on the session laptop. No answer leaves the laptop.
  Real mode refuses to build while the text file still contains CHECK: the wording must be the HuSSREC-approved file 07.
Merge:  python 04_src/15_listening_pages.py --merge DOWNLOADS_FOLDER
  Copies every <listener>.csv into the panel exports read by 09_import_ratings.py.
Replace: python 04_src/15_listening_pages.py --replace D07
  Gives an excluded listener's plan to a new listener under the code D07R, then rebuilds the pages.
  The original listener's rows stay in the export and the screening log. Rerunning 08 removes R plans.
Clips: the page plays the WAV files in 02_data/interim/clips (made on the Pi by 03_synthesise.py --write-audio,
plus the human recordings). In demo mode, missing clips are made by the mock.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
from pathlib import Path

import mock
from common import ROOT, derived_seed, done, is_demo, load_config, path, read_csv, write_csv

TEXT = ROOT / "07_docs" / "instruments" / "listening_page_text.json"
SESS = ROOT / "02_data" / "listening" / "sessions"
CLIPS = ROOT / "02_data" / "interim" / "clips"


def clip_file(cid: str) -> Path:
    return CLIPS / (cid.replace("|", "_") + ".wav")


def ensure_demo_clip(cfg, cid, system, sid, sents):
    p = clip_file(cid)
    if not p.exists():
        text = sents.get(sid, "attention").lower()
        mock.write_wav(p, mock.mock_waveform(text, system if system in ("L2_human",) else "L4_bibletts",
                                             derived_seed(cfg["seed"], "page", cid), seconds=1.0))
    return p


PAGE = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Listening session __LID__</title>
<style>body{font-family:Arial,sans-serif;max-width:760px;margin:24px auto;color:#000}h1{font-size:22px;border-bottom:3px solid #556B2F}
.box{border:2px solid #556B2F;padding:12px;margin:12px 0}.hide{display:none}button{font-size:16px;padding:6px 14px;margin:4px}
label{display:block;margin:6px 0}.opt label{display:inline-block;margin-right:14px}.muted{color:#555;font-size:13px}</style></head><body>
<h1>__TITLE__</h1><div id="info">__INFO__
<div class="box"><b>__CONSENT_HEAD__</b>__BOXES__</div>
<div class="box"><b>__BANDS_HEAD__</b>__BANDS__</div>
<button onclick="start()">__BEGIN__</button><p id="msg" class="muted"></p></div>
<div id="task" class="hide"><p class="muted" id="prog"></p><p id="how"></p>
<audio id="aud" preload="auto"></audio><button id="play" onclick="play()">__PLAY__</button>
<div id="dict" class="hide"><input id="txt" style="width:95%;font-size:18px" autocomplete="off">
<br><button onclick="ins('ɛ')">ɛ</button><button onclick="ins('ɔ')">ɔ</button></div>
<div id="mos" class="hide opt"><p><b>__QUESTION__</b></p>__SCALE__</div><br><button onclick="next()">__NEXT__</button></div>
<div id="end" class="hide"><p>__THANKS__</p></div>
<script>
const LID="__LID__", PANEL="__PANEL__", ITEMS=__ITEMS__, CAL=__CAL__, MAXPLAYS=__MAXPLAYS__, TXT=__TXT__;
let i=-1, plays=0, rows=[], t0=null, consent={}, bands={};
const all=CAL.concat(ITEMS);
function start(){
  for(let k=1;k<=5;k++){ if(!document.getElementById('c'+k).checked){
    document.getElementById('msg').textContent=TXT.consent_needed; return;} }
  for(let k=1;k<=5;k++){consent['consent'+k]='yes';}
  consent['share6']=document.getElementById('c6').checked?'yes':'no';
  document.querySelectorAll('select').forEach(s=>bands[s.id]=s.value);
  t0=new Date(); document.getElementById('info').classList.add('hide');
  document.getElementById('task').classList.remove('hide'); next(true);}
function play(){ if(PANEL==='D' && plays>=MAXPLAYS) return; plays++; const a=document.getElementById('aud'); a.currentTime=0; a.play();
  if(PANEL==='D' && plays>=MAXPLAYS) document.getElementById('play').disabled=true;}
function ins(ch){const t=document.getElementById('txt'); t.value+=ch; t.focus();}
function save(){ if(i<0) return; const it=all[i];
  let r={listener_id:LID, clip_id:it.clip_id, item_type:it.item_type};
  if(PANEL==='D'){ r.typed_text=document.getElementById('txt').value; r.plays=plays; }
  else { const s=document.querySelector('input[name=score]:checked'); if(!s) return false; r.score=s.value; }
  if(it.item_type!=='calibration') rows.push(r); return true;}
function next(first){
  if(!first){ if(plays===0){alert(TXT.play_first);return;} if(save()===false){alert(TXT.choose_rating);return;} }
  i++; plays=0; document.getElementById('play').disabled=false;
  if(i>=all.length){ finish(); return; }
  const it=all[i]; document.getElementById('aud').src=it.src;
  document.getElementById('prog').textContent=(it.item_type==='calibration'?TXT.practice:TXT.clip)+' '+(i+1)+' '+TXT.of+' '+all.length;
  document.getElementById('how').textContent=PANEL==='D'?TXT.how_d:TXT.how_m;
  document.getElementById('dict').classList.toggle('hide',PANEL!=='D'); document.getElementById('mos').classList.toggle('hide',PANEL!=='M');
  document.getElementById('txt').value=''; document.querySelectorAll('input[name=score]').forEach(x=>x.checked=false);}
function finish(){ const secs=Math.round((new Date()-t0)/1000);
  const head=['listener_id','consent1','consent2','consent3','consent4','consent5','share6','started_at','session_sec','age_band','region_band','gender_band','twi_reading_band','clip_id','item_type', PANEL==='D'?'typed_text':'score'].concat(PANEL==='D'?['plays']:[]);
  const q=v=>'"'+String(v==null?'':v).replace(/"/g,'""')+'"';
  let out=[head.join(',')];
  rows.forEach(r=>{const full=Object.assign({},consent,bands,{started_at:t0.toISOString(),session_sec:secs},r); out.push(head.map(h=>q(full[h])).join(','));});
  const blob=new Blob(['\\ufeff'+out.join('\\n')],{type:'text/csv;charset=utf-8'}); const a=document.createElement('a');
  a.href=URL.createObjectURL(blob); a.download=LID+'.csv'; a.click();
  document.getElementById('task').classList.add('hide'); document.getElementById('end').classList.remove('hide');}
</script></body></html>"""


def load_text(cfg) -> dict:
    raw = TEXT.read_text(encoding="utf-8")
    if not is_demo(cfg) and "CHECK" in raw:
        raise SystemExit("listening_page_text.json still contains CHECK. Copy the HuSSREC-approved wording from file 07 "
                         "word for word, remove every CHECK, then build the pages. No session runs on draft wording.")
    return json.loads(raw)


def info_html(t: dict, panel: str) -> str:
    out = [f"<p><b>{html.escape(t['information_head'])}</b></p>"]
    for para in t["information"]:
        out.append(f"<p><b>{html.escape(para['head'])}.</b> {html.escape(para['text'])}</p>")
        if para["id"] == t["task_after"]:
            task = t["task"][panel]
            out.append(f"<p><b>{html.escape(task['head'])}.</b> {html.escape(task['text'])}</p>")
    return "".join(out)


def build(cfg):
    t = load_text(cfg)
    sents = {r["sentence_id"]: r["text_full"] for r in read_csv(path(cfg, "sentences"))}
    logs = ROOT / cfg["paths"]["logs"]
    SESS.mkdir(parents=True, exist_ok=True)
    val = [r for r in read_csv(path(cfg, "sentences")) if r["side"] == "school" and r["split"] == "val"]
    n_pages = 0
    for panel in ("d", "m"):
        plan = read_csv(logs / f"plan_panel_{panel}.csv")
        for lid in sorted({r["listener_id"] for r in plan}):
            items, cal = [], []
            for k, (sysname) in enumerate(["L2_human", "L4_bibletts", "MAIN_school140", "L2_human", "L4_bibletts"][: cfg["listening"]["calibration_clips"]]):
                sid = val[k]["sentence_id"]
                cid = f"{sysname}|fp32|t0|{'stripped' if sysname == 'L4_bibletts' else 'full'}|{sid}"
                if is_demo(cfg):
                    ensure_demo_clip(cfg, cid, sysname, sid, sents)
                cal.append({"clip_id": cid, "item_type": "calibration", "src": "../../interim/clips/" + clip_file(cid).name})
            for r in [x for x in plan if x["listener_id"] == lid]:
                if is_demo(cfg):
                    ensure_demo_clip(cfg, r["clip_id"], r["system"], r["sentence_id"], sents)
                elif not clip_file(r["clip_id"]).exists():
                    raise SystemExit(f"Missing clip {clip_file(r['clip_id']).name}. Generate all clips on the Pi first.")
                items.append({"clip_id": r["clip_id"], "item_type": r["item_type"], "src": "../../interim/clips/" + clip_file(r["clip_id"]).name})
            boxes = "".join(f'<label><input type="checkbox" id="c{k}"> {k}. {html.escape(t["consent"][k - 1])}</label>' for k in range(1, 7))
            bands = "".join(f'<label>{html.escape(b["label"])} <select id="{b["id"]}">' +
                            "".join(f"<option>{html.escape(o)}</option>" for o in b["options"]) + "</select></label>" for b in t["bands"])
            scale = "".join(f'<label><input type="radio" name="score" value="{o["value"]}"> {o["value"]} {html.escape(o["label"])}</label>'
                            for o in t["scale"])
            txt = dict(t["messages"], practice=t["labels"]["practice"], clip=t["labels"]["clip"], of=t["labels"]["of"],
                       how_d=t["how_dictation"], how_m=t["how_rating"])
            page = (PAGE.replace("__LID__", lid).replace("__PANEL__", panel.upper()).replace("__TITLE__", html.escape(t["title"]))
                    .replace("__INFO__", info_html(t, panel.upper())).replace("__CONSENT_HEAD__", html.escape(t["consent_head"]))
                    .replace("__BOXES__", boxes).replace("__BANDS_HEAD__", html.escape(t["bands_head"])).replace("__BANDS__", bands).replace("__SCALE__", scale)
                    .replace("__THANKS__", html.escape(t["thanks"])).replace("__QUESTION__", html.escape(t["rating_question"]))
                    .replace("__BEGIN__", html.escape(t["buttons"]["begin"])).replace("__PLAY__", html.escape(t["buttons"]["play"]))
                    .replace("__NEXT__", html.escape(t["buttons"]["next"])).replace("__TXT__", json.dumps(txt, ensure_ascii=False))
                    .replace("__ITEMS__", json.dumps(items, ensure_ascii=False)).replace("__CAL__", json.dumps(cal, ensure_ascii=False))
                    .replace("__MAXPLAYS__", str(cfg["listening"]["max_plays_dictation"])))
            (SESS / f"{lid}.html").write_text(page, encoding="utf-8")
            n_pages += 1
    done(f"{n_pages} listening pages written to 02_data/listening/sessions",
         "Pilot them with 3 adults outside the panels, then run the sessions (Appendix A, A8b)")


def merge(cfg, folder: Path):
    out = {"D": [], "M": []}
    for f in sorted(folder.glob("*.csv")):
        lid = f.stem
        if lid[:1] not in out:
            continue
        with open(f, newline="", encoding="utf-8-sig") as fh:
            out[lid[:1]].extend(csv.DictReader(fh))
    if out["D"]:
        write_csv(path(cfg, "dictations_raw"), out["D"])
    if out["M"]:
        write_csv(path(cfg, "ratings_raw"), out["M"])
    done(f"Merged {len(out['D'])} dictation rows and {len(out['M'])} rating rows. Never edit these files by hand",
         "python 04_src/09_import_ratings.py")


def replace(cfg, lid: str):
    panel = lid[:1].lower()
    plan_path = ROOT / cfg["paths"]["logs"] / f"plan_panel_{panel}.csv"
    plan = read_csv(plan_path)
    rows = [r for r in plan if r["listener_id"] == lid]
    new = lid + "R"
    if not rows:
        raise SystemExit(f"No plan rows for {lid}. Use a code from the plan, such as D07 or M12.")
    if any(r["listener_id"] == new for r in plan):
        raise SystemExit(f"{new} already exists. Each listener is replaced once at most.")
    write_csv(plan_path, plan + [dict(r, listener_id=new) for r in rows])
    done(f"Plan of {lid} copied to {new}. Log the reason for the replacement in the session log")
    build(cfg)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--merge", default="")
    ap.add_argument("--replace", default="")
    a = ap.parse_args()
    cfg = load_config()
    if a.replace:
        replace(cfg, a.replace)
    elif a.merge:
        merge(cfg, Path(a.merge))
    else:
        build(cfg)
