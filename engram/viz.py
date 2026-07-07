"""Self-contained interactive HTML visualization (canvas force layout).
No external assets — works offline, embeds the graph as JSON."""

from __future__ import annotations

import json
from pathlib import Path

from .store import Store

_MAX_VIZ_NODES = 4000

_TEMPLATE = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>engram graph</title>
<style>
  html,body{margin:0;height:100%;background:#0e1117;color:#dde;font:13px system-ui,sans-serif;overflow:hidden}
  #c{display:block;width:100vw;height:100vh}
  #panel{position:fixed;top:0;right:0;width:320px;max-height:100vh;overflow:auto;
    background:#161b22ee;border-left:1px solid #333;padding:12px;display:none}
  #panel h3{margin:0 0 6px;font-size:14px;word-break:break-all}
  #panel .kv{color:#8b949e;margin:2px 0}
  #panel .edge{margin:2px 0;font-size:12px;word-break:break-all}
  #search{position:fixed;top:10px;left:10px;width:260px;padding:6px 10px;
    background:#161b22;border:1px solid #444;color:#dde;border-radius:6px}
  #legend{position:fixed;bottom:10px;left:10px;background:#161b22cc;padding:8px 10px;
    border-radius:6px;font-size:12px;max-width:340px}
  .lg{display:inline-block;margin-right:10px;white-space:nowrap}
  .dot{display:inline-block;width:9px;height:9px;border-radius:50%;margin-right:4px}
  #stats{position:fixed;top:10px;right:10px;background:#161b22cc;padding:6px 10px;border-radius:6px;font-size:12px}
</style></head><body>
<canvas id="c"></canvas>
<input id="search" placeholder="search nodes... (enter to focus)">
<div id="stats"></div>
<div id="legend"></div>
<div id="panel"></div>
<script>
const DATA = __DATA__;
const canvas=document.getElementById('c'),ctx=canvas.getContext('2d');
let W,H;function resize(){W=canvas.width=innerWidth;H=canvas.height=innerHeight}
resize();addEventListener('resize',resize);
const N=DATA.nodes,E=DATA.links;
const idx={};N.forEach((n,i)=>idx[n.id]=i);
const PAL=['#58a6ff','#f78166','#7ee787','#d2a8ff','#ffa657','#79c0ff','#ff7b72',
'#56d364','#e3b341','#b392f0','#f0883e','#39c5cf','#eac55f','#fa7970','#7ce38b'];
const deg=new Array(N.length).fill(0);
const edges=E.map(e=>{const s=idx[e.source],t=idx[e.target];
  if(s===undefined||t===undefined)return null;deg[s]++;deg[t]++;
  return {s,t,rel:e.relation,conf:e.confidence}}).filter(Boolean);
// layout: community-anchored initial positions + velocity Verlet relaxation
const comms=[...new Set(N.map(n=>n.community))];
const canchor={};comms.forEach((c,i)=>{const a=2*Math.PI*i/comms.length;
  canchor[c]=[W/2+0.33*Math.min(W,H)*Math.cos(a),H/2+0.33*Math.min(W,H)*Math.sin(a)]});
let rng=42;function rnd(){rng=(rng*1103515245+12345)&0x7fffffff;return rng/0x7fffffff}
const px=new Float64Array(N.length),py=new Float64Array(N.length),
      vx=new Float64Array(N.length),vy=new Float64Array(N.length);
N.forEach((n,i)=>{const a=canchor[n.community]||[W/2,H/2];
  px[i]=a[0]+(rnd()-.5)*160;py[i]=a[1]+(rnd()-.5)*160});
let iter=0;const MAXIT=Math.min(300,60000/Math.sqrt(N.length+1));
// spatial grid repulsion for O(n) per frame
function step(){
  const cell=90,grid=new Map();
  for(let i=0;i<N.length;i++){const k=((px[i]/cell)|0)+':'+((py[i]/cell)|0);
    (grid.get(k)||grid.set(k,[]).get(k)).push(i)}
  for(let i=0;i<N.length;i++){
    const gx=(px[i]/cell)|0,gy=(py[i]/cell)|0;
    for(let dx=-1;dx<=1;dx++)for(let dy=-1;dy<=1;dy++){
      const cellNodes=grid.get((gx+dx)+':'+(gy+dy));if(!cellNodes)continue;
      for(const j of cellNodes){if(j<=i)continue;
        let ddx=px[i]-px[j],ddy=py[i]-py[j];let d2=ddx*ddx+ddy*ddy;
        if(d2<1)d2=1;if(d2>8100)continue;const f=1400/d2;
        const d=Math.sqrt(d2);ddx/=d;ddy/=d;
        vx[i]+=ddx*f;vy[i]+=ddy*f;vx[j]-=ddx*f;vy[j]-=ddy*f}}}
  for(const e of edges){const dx=px[e.t]-px[e.s],dy=py[e.t]-py[e.s];
    const d=Math.sqrt(dx*dx+dy*dy)||1;const f=(d-60)*0.012;
    vx[e.s]+=dx/d*f;vy[e.s]+=dy/d*f;vx[e.t]-=dx/d*f;vy[e.t]-=dy/d*f}
  for(let i=0;i<N.length;i++){const a=canchor[N[i].community]||[W/2,H/2];
    vx[i]+=(a[0]-px[i])*0.002;vy[i]+=(a[1]-py[i])*0.002;
    vx[i]*=0.85;vy[i]*=0.85;px[i]+=vx[i];py[i]+=vy[i]}
  iter++}
let scale=1,ox=0,oy=0,sel=-1,hover=-1;
function draw(){
  ctx.setTransform(1,0,0,1,0,0);ctx.clearRect(0,0,W,H);
  ctx.setTransform(scale,0,0,scale,ox,oy);
  ctx.lineWidth=0.6/scale;
  for(const e of edges){
    const active=(sel===e.s||sel===e.t);
    ctx.strokeStyle=active?'#e3b341':(e.conf==='EXTRACTED'?'#8b949e55':'#8b949e22');
    ctx.beginPath();ctx.moveTo(px[e.s],py[e.s]);ctx.lineTo(px[e.t],py[e.t]);ctx.stroke()}
  for(let i=0;i<N.length;i++){
    const r=Math.min(3+Math.sqrt(deg[i]),14)/Math.sqrt(scale);
    ctx.fillStyle=PAL[(N[i].community??0)%PAL.length];
    if(i===sel){ctx.strokeStyle='#fff';ctx.lineWidth=2/scale}
    ctx.beginPath();ctx.arc(px[i],py[i],r,0,7);ctx.fill();
    if(i===sel)ctx.stroke();
    if(scale>1.2||deg[i]>15||i===sel||i===hover){
      ctx.fillStyle='#dde';ctx.font=(11/scale)+'px sans-serif';
      ctx.fillText(N[i].label,px[i]+r+2,py[i]+3/scale)}}
}
function frame(){if(iter<MAXIT){step();step()}draw();requestAnimationFrame(frame)}
frame();
function pick(mx,my){const x=(mx-ox)/scale,y=(my-oy)/scale;let best=-1,bd=144;
  for(let i=0;i<N.length;i++){const dx=px[i]-x,dy=py[i]-y,d=dx*dx+dy*dy;
    if(d<bd){bd=d;best=i}}return best}
let drag=false,lx=0,ly=0;
canvas.onmousedown=e=>{drag=true;lx=e.clientX;ly=e.clientY};
canvas.onmousemove=e=>{if(drag){ox+=e.clientX-lx;oy+=e.clientY-ly;lx=e.clientX;ly=e.clientY}
  else hover=pick(e.clientX,e.clientY)};
canvas.onmouseup=e=>{drag=false};
canvas.onclick=e=>{sel=pick(e.clientX,e.clientY);showPanel()};
canvas.onwheel=e=>{e.preventDefault();const f=e.deltaY<0?1.15:0.87;
  ox=e.clientX-(e.clientX-ox)*f;oy=e.clientY-(e.clientY-oy)*f;scale*=f};
function showPanel(){const p=document.getElementById('panel');
  if(sel<0){p.style.display='none';return}
  const n=N[sel];let h='<h3>'+esc(n.id)+'</h3>';
  h+='<div class="kv">kind: '+esc(n.kind)+'</div>';
  if(n.source_file)h+='<div class="kv">'+esc(n.source_file)+' '+esc(n.source_location||'')+'</div>';
  if(n.community_name)h+='<div class="kv">community: '+esc(n.community_name)+'</div>';
  h+='<div class="kv">degree: '+deg[sel]+'</div><hr>';
  for(const e of edges){if(e.s===sel)h+='<div class="edge">→ '+e.rel+' '+esc(N[e.t].id)+'</div>';
    else if(e.t===sel)h+='<div class="edge">← '+e.rel+' '+esc(N[e.s].id)+'</div>'}
  p.innerHTML=h;p.style.display='block'}
function esc(s){return (s??'').replace(/&/g,'&amp;').replace(/</g,'&lt;')}
document.getElementById('search').addEventListener('keydown',e=>{
  if(e.key!=='Enter')return;const q=e.target.value.toLowerCase();if(!q)return;
  const i=N.findIndex(n=>n.id.toLowerCase().includes(q)||n.label.toLowerCase().includes(q));
  if(i>=0){sel=i;ox=W/2-px[i]*scale;oy=H/2-py[i]*scale;showPanel()}});
document.getElementById('stats').textContent=N.length+' nodes · '+edges.length+' edges';
const lg=document.getElementById('legend');
lg.innerHTML=DATA.communities.slice(0,12).map(c=>
  '<span class="lg"><span class="dot" style="background:'+PAL[c.id%PAL.length]+'"></span>'
  +esc(c.label)+' ('+c.size+')</span>').join('');
</script></body></html>
"""


def to_html(store: Store, out_path: Path) -> str:
    n_nodes = store.node_count()
    aggregate = n_nodes > _MAX_VIZ_NODES
    comm_rows = store.conn.execute(
        "SELECT id, label, size FROM communities ORDER BY size DESC").fetchall()
    communities = [{"id": r["id"], "label": r["label"], "size": r["size"]} for r in comm_rows]

    if not aggregate:
        nodes = [{
            "id": r["key"], "label": r["name"], "kind": r["kind"],
            "source_file": r["file_path"],
            "source_location": f"L{r['line_start']}" if r["line_start"] else "",
            "community": r["community"] if r["community"] is not None else 0,
            "community_name": None,
        } for r in store.conn.execute(
            "SELECT n.*, f.path AS file_path FROM nodes n LEFT JOIN files f ON n.file_id=f.id")]
        cname = {c["id"]: c["label"] for c in communities}
        for n in nodes:
            n["community_name"] = cname.get(n["community"])
        links = [{
            "source": r["src_key"], "target": r["dst_key"],
            "relation": r["relation"], "confidence": r["confidence"],
        } for r in store.conn.execute(
            "SELECT e.relation, e.confidence, a.key AS src_key, b.key AS dst_key "
            "FROM edges e JOIN nodes a ON e.src=a.id JOIN nodes b ON e.dst=b.id")]
    else:
        # community-level aggregation for very large graphs
        nodes = [{
            "id": f"community:{c['id']}", "label": c["label"], "kind": "community",
            "source_file": None, "source_location": "",
            "community": c["id"], "community_name": c["label"],
        } for c in communities]
        agg: dict[tuple[int, int], int] = {}
        for r in store.conn.execute(
                "SELECT a.community ca, b.community cb FROM edges e "
                "JOIN nodes a ON e.src=a.id JOIN nodes b ON e.dst=b.id "
                "WHERE a.community IS NOT NULL AND b.community IS NOT NULL "
                "AND a.community != b.community"):
            k = (r["ca"], r["cb"])
            agg[k] = agg.get(k, 0) + 1
        links = [{"source": f"community:{a}", "target": f"community:{b}",
                  "relation": f"{n} edges", "confidence": "EXTRACTED"}
                 for (a, b), n in agg.items()]

    data = {"nodes": nodes, "links": links, "communities": communities}
    html = _TEMPLATE.replace("__DATA__", json.dumps(data, ensure_ascii=False))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html, encoding="utf-8")
    return "community-aggregated view" if aggregate else "full view"
