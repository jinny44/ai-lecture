// app.js — UI 제어 + 진행 이벤트 폴링 + AlphaFold 3D 렌더 + 라이브 노트북 콘솔
"use strict";

const TARGETS = [
  { key:"oncology",   emo:"🧬", label:"항암제",     protein:"EGFR 티로신 카이네이즈", uniprot:"P00533", desc:"암세포 증식 신호 효소를 차단" },
  { key:"antiviral",  emo:"🦠", label:"항바이러스제", protein:"SARS-CoV-2 메인 프로테아제", uniprot:"P0DTD1", desc:"바이러스 복제 효소를 억제" },
  { key:"antiinflam", emo:"🔥", label:"항염증제",     protein:"COX-2 효소",          uniprot:"P35354", desc:"염증 유발 효소를 선택 억제" },
];

let selected = null, selectedAf = null, pollTimer = null, jobId = null, eventCursor = 0, pollGeneration = 0;
const $ = s => document.querySelector(s);
const molCards = {};

// ---------- 타깃 카드 ----------
function populateTargets(gridId, onSelect){
  const grid = $("#"+gridId); grid.innerHTML = "";
  TARGETS.forEach(t=>{
    const el = document.createElement("div");
    el.className = "target-card";
    el.innerHTML = `<div class="tick">✔</div><div class="emo">${t.emo}</div>
      <div class="tl">${t.label}</div>
      <div class="tp">🎯 ${t.protein}<br><span style="color:#5a6ba0">UniProt ${t.uniprot}</span></div>
      <div class="td">${t.desc}</div>`;
    el.onclick = ()=>{
      grid.querySelectorAll(".target-card").forEach(c=>c.classList.remove("sel"));
      el.classList.add("sel"); onSelect(t.key);
    };
    grid.appendChild(el);
  });
}
function buildTargets(){
  populateTargets("targetGrid",key=>{selected=key; $("#startBtn").disabled=false;});
  populateTargets("afTargetGrid",key=>{selectedAf=key; $("#startAfBtn").disabled=false;});
}

function activateTab(name){
  document.querySelectorAll(".tab").forEach(b=>b.classList.toggle("active",b.dataset.tab===name));
  document.querySelectorAll(".tabpane").forEach(p=>p.classList.toggle("active",p.id==="pane-"+name));
}

// ---------- 탭 ----------
function setupTabs(){
  document.querySelectorAll(".tab").forEach(btn=>{
    btn.onclick = ()=>activateTab(btn.dataset.tab);
  });
}

// ---------- 라이브 라인 차트 ----------
function LineChart(canvas, opts){
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height, pad = 22;
  let pts = []; const color = opts.color||"#5b8cff"; const xmax = opts.xmax||60;
  const autoY = opts.ymin===undefined;
  function draw(){
    ctx.clearRect(0,0,W,H);
    ctx.strokeStyle="#223"; ctx.lineWidth=1;
    for(let i=0;i<=4;i++){const y=pad+(H-2*pad)*i/4; ctx.beginPath(); ctx.moveTo(pad,y); ctx.lineTo(W-6,y); ctx.stroke();}
    if(!pts.length) return;
    let lo=opts.ymin, hi=opts.ymax;
    if(autoY){lo=Math.min(...pts.map(p=>p.y)); hi=Math.max(...pts.map(p=>p.y)); if(hi-lo<1e-6)hi=lo+1; const m=(hi-lo)*.1; lo-=m; hi+=m;}
    const xm=Math.max(xmax, pts[pts.length-1].x+1);
    const X=x=>pad+(W-pad-6)*(x/xm), Y=y=>pad+(H-2*pad)*(1-(y-lo)/(hi-lo));
    ctx.beginPath(); ctx.moveTo(X(pts[0].x),H-pad);
    pts.forEach(p=>ctx.lineTo(X(p.x),Y(p.y))); ctx.lineTo(X(pts[pts.length-1].x),H-pad); ctx.closePath();
    const g=ctx.createLinearGradient(0,0,0,H); g.addColorStop(0,color+"55"); g.addColorStop(1,color+"00");
    ctx.fillStyle=g; ctx.fill();
    ctx.beginPath(); ctx.strokeStyle=color; ctx.lineWidth=2.4; ctx.lineJoin="round";
    pts.forEach((p,i)=> i?ctx.lineTo(X(p.x),Y(p.y)):ctx.moveTo(X(p.x),Y(p.y))); ctx.stroke();
    const last=pts[pts.length-1];
    ctx.fillStyle=color; ctx.beginPath(); ctx.arc(X(last.x),Y(last.y),4,0,7); ctx.fill();
    ctx.fillStyle="#e8edff"; ctx.font="bold 12px sans-serif"; ctx.textAlign="right";
    ctx.fillText(last.y.toFixed(opts.dp||3), W-10, 16);
  }
  return { reset(){pts=[]; draw();}, push(x,y){pts.push({x,y}); if(pts.length>240)pts.shift(); draw();} };
}
let bindChart, toxChart, dockChart;

// ---------- 스테이지 ----------
const STAGE_DEFS = [
  {id:1,name:"AlphaFold 구조예측"}, {id:2,name:"학습 데이터 생성"},
  {id:3,name:"결합력 신경망 학습"}, {id:4,name:"독성 분류기 학습"},
  {id:5,name:"후보 스크리닝"}, {id:6,name:"종합 평가·선정"},
];
function buildStages(){
  const box=$("#stages"); box.innerHTML="";
  STAGE_DEFS.forEach(s=>{
    const el=document.createElement("div"); el.className="stage"; el.id="stg"+s.id;
    el.innerHTML=`<div class="dot">${s.id}</div><div><div class="sname">${s.name}</div><div class="sdet"></div></div>`;
    box.appendChild(el);
  });
}
function setStage(id,detail){
  STAGE_DEFS.forEach(s=>{
    const el=$("#stg"+s.id); if(!el)return;
    if(s.id<id){el.className="stage done"; el.querySelector(".dot").textContent="✓";}
    else if(s.id===id){el.className="stage active"; if(detail)el.querySelector(".sdet").textContent=detail;}
    else el.className="stage";
  });
}

// ---------- 후보 카드 ----------
const CLSKR={kinase:"카이네이즈 억제제",antiviral:"항바이러스제",nsaid:"소염진통제"};
function buildMolecules(mols){
  const grid=$("#molGrid"); grid.innerHTML="";
  $("#libCount").textContent=`(실제 승인 의약품 ${mols.length}종)`;
  mols.forEach(m=>{
    const f=m.features;
    const el=document.createElement("div"); el.className="mol";
    el.innerHTML=`<div class="badge">완료</div><div class="mol-ic">💊</div>
      <div class="mname">${m.name}</div><div class="mnick">${m.nick}</div>
      <div class="mcls ${m.cls}">${CLSKR[m.cls]||m.cls}</div>
      <div class="mrow"><span>분자량 MW</span><b>${f.MW}</b></div>
      <div class="mrow"><span>지용성 logP</span><b>${f.logP}</b></div>
      <div class="mrow"><span>극성면적 TPSA</span><b>${f.TPSA}</b></div>
      <div class="pred">
        <div style="display:flex;justify-content:space-between"><span>결합력</span><b class="pb-bind">–</b></div>
        <div class="pbar"><i class="bi-bind" style="width:0;background:#36e0c8"></i></div>
        <div style="display:flex;justify-content:space-between"><span>독성위험</span><b class="pb-tox">–</b></div>
        <div class="pbar"><i class="bi-tox" style="width:0;background:#ff6b8b"></i></div>
      </div>
      <div class="smiles">${m.smiles}</div>`;
    grid.appendChild(el); molCards[m.name]=el;
  });
}

// ========== AlphaFold 3D 렌더러 ==========
const AF = {
  coords:null, plddt:null, pocket:new Set(), angle:0, raf:null, running:false,
  srcTag(src){
    return src && src.indexOf("alphafold")===0
      ? '<span style="color:#4ade80">● 실제 AlphaFold-DB 구조</span>'
      : '<span style="color:#ffd166">● 오프라인 대체 구조</span>';
  },
  start(ev){
    $("#afEmpty").classList.add("hidden"); $("#afBody").classList.remove("hidden");
    $("#afInfo").innerHTML=`
      <div class="chip">🧬 <b>${ev.protein}</b></div>
      <div class="chip">UniProt <b>${ev.uniprot}</b></div>
      <div class="chip">전체 <b>${ev.residues}</b> 잔기</div>
      <div class="chip">AlphaFold-DB ${ev.afdb
        ? `<a href="https://alphafold.ebi.ac.uk/entry/${ev.afdb}" target="_blank" rel="noopener">${ev.afdb} ↗</a>`
        : "<b>등록 항목 없음</b>"}</div>
      <div class="chip">${this.srcTag(ev.source)}</div>`;
    $("#afOverlay").textContent="AlphaFold-DB 구조 로딩…";
    this.coords=null; this.pocket=new Set();
    if(!this.running){ this.running=true; this.loop(); }
  },
  update(ev){
    this.coords=ev.coords; this.plddt=ev.plddt;
    $("#afMean").textContent=ev.mean_plddt;
    $("#afMeanBar").style.width=ev.mean_plddt+"%";
    if(ev.frame!==undefined) $("#afRecycle").textContent=`구조 정렬 중 ${ev.frame+1} / ${ev.total}`;
  },
  done(ev){
    this.coords=ev.coords; this.plddt=ev.plddt; this.pocket=new Set(ev.pocket);
    $("#afMean").textContent=ev.mean_plddt; $("#afMeanBar").style.width=ev.mean_plddt+"%";
    const real=ev.source&&ev.source.indexOf("alphafold")===0;
    $("#afRecycle").innerHTML=(real?"✓ 실제 예측 구조 로드 완료":"✓ 대체 구조 표시")+" — 활성부위 포켓 확정";
    $("#afOverlay").textContent=`${ev.n_full} 잔기 · 자동 회전`;
    $("#bVeryhigh").textContent=ev.bands.veryhigh; $("#bConfident").textContent=ev.bands.confident;
    $("#bLow").textContent=ev.bands.low; $("#bVerylow").textContent=ev.bands.verylow;
    $("#bPocket").textContent=ev.pocket.length;
    $("#afBadge").textContent=(real?"AFDB ":"대체 ")+"pLDDT "+ev.mean_plddt;
  },
  color(p){ return p>=90?"#0053D6":p>=70?"#65CBF3":p>=50?"#FFDB13":"#FF7D45"; },
  loop(){
    const cv=$("#afCanvas"), ctx=cv.getContext("2d");
    const W=cv.width,H=cv.height;
    const render=()=>{
      ctx.clearRect(0,0,W,H);
      if(this.coords){
        this.angle+=0.006;
        const ca=Math.cos(this.angle), sa=Math.sin(this.angle);
        const n=this.coords.length, pr=[];
        for(let i=0;i<n;i++){
          const [x,y,z]=this.coords[i];
          const rx=x*ca - z*sa, rz=x*sa + z*ca;    // Y축 회전
          pr.push({sx:W/2+rx*150, sy:H/2 - y*150, depth:rz, i});
        }
        // 백본 선 (깊이 무관, 연결 순서대로)
        ctx.lineWidth=2; ctx.strokeStyle="rgba(120,150,220,.35)";
        ctx.beginPath();
        for(let i=0;i<n;i++){ const p=pr[i]; i?ctx.lineTo(p.sx,p.sy):ctx.moveTo(p.sx,p.sy); }
        ctx.stroke();
        // 잔기 구슬 (깊이 정렬: 뒤→앞)
        const order=[...pr].sort((a,b)=>a.depth-b.depth);
        for(const p of order){
          const t=(p.depth+1.6)/3.2;                // 깊이 0~1
          const isP=this.pocket.has(p.i);
          const rad=(isP?4.2:2.6)*(0.7+0.5*t);
          ctx.globalAlpha=0.45+0.55*t;
          ctx.fillStyle=isP?"#ff4dd2":this.color(this.plddt?this.plddt[p.i]:75);
          ctx.beginPath(); ctx.arc(p.sx,p.sy,rad,0,7); ctx.fill();
          if(isP){ ctx.globalAlpha=0.9; ctx.strokeStyle="#ff9ae8"; ctx.lineWidth=1.3; ctx.stroke(); }
        }
        ctx.globalAlpha=1;
      }
      this.raf=requestAnimationFrame(render);
    };
    render();
  },
  reset(){ this.coords=null; this.pocket=new Set(); $("#afBadge").textContent=""; }
};

// ========== 노트북 콘솔 ==========
const NB = {
  cells:{}, order:[],
  env(){ $("#nbEnv").innerHTML=`<b>$</b> python3 server.py &nbsp;·&nbsp; Python 3.13 · numpy 2.5 &nbsp;·&nbsp; backend polling <b>live</b>`; },
  clear(){ this.cells={}; this.order=[]; $("#notebook").innerHTML=""; $("#codeBadge").textContent=""; },
  newCell(ev){
    // 이전 셀 완료 처리
    this.order.forEach(id=>this.finish(id));
    const n=this.order.length+1;
    const el=document.createElement("div"); el.className="nb-cell running"; el.id="nb-"+ev.cell;
    const code=ev.code.replace(/#.*$/gm, m=>`<span class="cm">${m}</span>`);
    el.innerHTML=`<div class="nb-head"><span class="nb-in">In [${n}]:</span>
        <span class="nb-title">${ev.title}</span>
        <span class="nb-status run">실행 중</span></div>
      <div class="nb-code">${code}</div>
      <div class="nb-out"></div>`;
    $("#notebook").appendChild(el);
    this.cells[ev.cell]={el, out:el.querySelector(".nb-out")};
    this.order.push(ev.cell);
    this.cursor(ev.cell);
    $("#codeBadge").textContent=n+" 셀";
    el.scrollIntoView({block:"nearest",behavior:"smooth"});
  },
  cursor(id){
    const c=this.cells[id]; if(!c)return;
    if(!c.cur){ c.cur=document.createElement("span"); c.cur.className="nb-cursor"; }
    c.out.appendChild(c.cur);
  },
  log(ev){
    const c=this.cells[ev.cell]; if(!c)return;
    const ln=document.createElement("span");
    ln.className="ln"+(ev.text.startsWith("[완료]")?" done-ln":"");
    ln.textContent=ev.text;
    if(c.cur) c.out.insertBefore(ln, c.cur); else c.out.appendChild(ln);
    c.el.scrollIntoView({block:"nearest",behavior:"smooth"});
  },
  finish(id){
    const c=this.cells[id]; if(!c||c.fin)return; c.fin=true;
    c.el.classList.remove("running"); c.el.classList.add("done");
    const st=c.el.querySelector(".nb-status"); st.className="nb-status ok"; st.textContent="✓ 완료";
    if(c.cur){ c.cur.remove(); c.cur=null; }
  },
  finishAll(){ this.order.forEach(id=>this.finish(id)); }
};

// ---------- 메인 실행 ----------
function run(){
  $("#modePanel").classList.add("hidden");
  $("#setupPanel").classList.add("hidden");
  $("#afSetupPanel").classList.add("hidden");
  document.querySelector('.tab[data-tab="screen"]').classList.remove("hidden");
  $("#tabbar").classList.remove("hidden");
  ["pipelinePanel","libPanel"].forEach(id=>$("#"+id).classList.remove("hidden"));
  $("#resultPanel").classList.add("hidden");
  activateTab("screen");
  buildStages();
  const t=TARGETS.find(x=>x.key===selected);
  $("#targetChip").textContent=`${t.emo} ${t.label}`;

  bindChart=LineChart($("#bindLoss"),{color:"#36e0c8",xmax:60,dp:4});
  toxChart =LineChart($("#toxLoss"), {color:"#ff6b8b",xmax:40,dp:4});
  dockChart=LineChart($("#dockCanvas"),{color:"#5b8cff",xmax:30,dp:3});
  bindChart.reset(); toxChart.reset(); dockChart.reset();
  AF.reset(); NB.clear(); NB.env();

  beginJob(selected,"screen");
}

function runAlphafold(){
  if(!selectedAf)return;
  $("#modePanel").classList.add("hidden");
  $("#setupPanel").classList.add("hidden");
  $("#afSetupPanel").classList.add("hidden");
  ["pipelinePanel","libPanel","resultPanel"].forEach(id=>$("#"+id).classList.add("hidden"));
  document.querySelector('.tab[data-tab="screen"]').classList.add("hidden");
  $("#tabbar").classList.remove("hidden");
  $("#afEmpty").classList.remove("hidden"); $("#afBody").classList.add("hidden");
  AF.reset(); NB.clear(); NB.env(); activateTab("alpha");
  beginJob(selectedAf,"alphafold");
}

function beginJob(target,mode){
  if(pollTimer) clearTimeout(pollTimer);
  jobId=null; eventCursor=0;
  const generation=++pollGeneration;
  const action=mode==="alphafold"?"AlphaFold 구조 조회":"스크리닝";
  fetch("/api/run",{method:"POST",headers:{"Content-Type":"application/json"},
    body:JSON.stringify({target,mode})})
    .then(r=>{if(!r.ok)throw new Error(`HTTP ${r.status}`);return r.json();})
    .then(d=>{if(generation!==pollGeneration)return;jobId=d.job_id; pollEvents(generation);})
    .catch(e=>{if(generation===pollGeneration)alert(action+"을 시작하지 못했습니다: "+e.message);});
}

async function pollEvents(generation){
  if(generation!==pollGeneration||!jobId)return;
  try{
    const r=await fetch(`/api/events?id=${encodeURIComponent(jobId)}&after=${eventCursor}`,{cache:"no-store"});
    if(!r.ok)throw new Error(`HTTP ${r.status}`);
    const d=await r.json();
    d.events.forEach(handle);
    eventCursor=d.next;
    if(d.error)throw new Error(d.error);
    if(d.done){NB.finishAll();jobId=null;return;}
    pollTimer=setTimeout(()=>pollEvents(generation),250);
  }catch(e){
    if(generation===pollGeneration){jobId=null;alert("스크리닝 중 오류가 발생했습니다: "+e.message);}
  }
}

function handle(d){
  switch(d.type){
    case "candidates": buildMolecules(d.molecules); break;
    case "stage": setStage(d.id,d.detail); break;
    case "console": NB.newCell(d); break;
    case "log": NB.log(d); break;
    case "af_start": AF.start(d); break;
    case "af_frame": AF.update(d); break;
    case "af_done": AF.done(d); break;
    case "train":
      if(d.model==="binding") bindChart.push(d.epoch,d.loss); else toxChart.push(d.epoch,d.loss);
      break;
    case "scored": {
      const el=molCards[d.name];
      if(el){
        el.classList.add("scoring","scored");
        Object.values(molCards).forEach(c=>{if(c!==el)c.classList.remove("scoring");});
        el.querySelector(".pb-bind").textContent="pIC50 "+d.binding;
        el.querySelector(".pb-tox").textContent=Math.round(d.tox*100)+"%";
        el.querySelector(".bi-bind").style.width=Math.min(100,(d.binding-3.5)/6*100)+"%";
        el.querySelector(".bi-tox").style.width=(d.tox*100)+"%";
      }
      break;
    }
    case "dock":
      $("#dockWho").textContent=findNick(d.name);
      if(d.step===0) dockChart.reset();
      dockChart.push(d.step,d.best);
      break;
    case "final": showFinal(d); break;
  }
}
function findNick(name){
  const el=molCards[name];
  return el? el.querySelector(".mname").textContent : name;
}

// ---------- 결과 ----------
function showFinal(d){
  setStage(7);
  $("#resultPanel").classList.remove("hidden");
  const w=d.winner;
  const SC={"결합력":"#36e0c8","안전성":"#4ade80","도킹적합":"#5b8cff","약물성":"#ffd166"};
  $("#winner").innerHTML=`<div class="wmedal">🏆</div>
    <div class="winfo"><div class="wtag">최적 후보 물질</div>
      <div class="wname">${w.name}<small>${w.nick}</small></div>
      <div class="wcode">예측 결합력 pIC50 ${w.binding} · 독성 ${Math.round(w.tox*100)}% · 도킹 ${w.dock} kcal/mol · ${CLSKR[w.cls]||w.cls}</div>
      <ul class="reasons">${d.reasons.map(r=>`<li>${r}</li>`).join("")}</ul></div>
    <div class="wscore"><div class="big">${(w.composite*100).toFixed(0)}</div><div class="lbl">종합점수</div></div>`;
  const tbl=$("#rankTable"); tbl.innerHTML="";
  d.ranking.forEach(r=>{
    const sc=r.scores;
    const brk=Object.keys(sc).map(k=>`<span title="${k} ${(sc[k]*100).toFixed(0)}"><i style="height:${sc[k]*100}%;background:${SC[k]}"></i></span>`).join("");
    const el=document.createElement("div"); el.className="rrow"+(r.rank===1?" top":"");
    el.innerHTML=`<div class="rk">${r.rank===1?"🥇":r.rank===2?"🥈":r.rank===3?"🥉":r.rank}</div>
      <div class="rname"><b>${r.name}</b><small>${r.nick}</small></div>
      <div class="rcomp">${(r.composite*100).toFixed(1)}</div>
      <div class="rbreak">${brk}</div>`;
    tbl.appendChild(el);
  });
}

// ---------- 다시 ----------
function reset(){
  pollGeneration++;
  if(pollTimer) clearTimeout(pollTimer);
  pollTimer=null; jobId=null;
  $("#tabbar").classList.add("hidden");
  $("#modePanel").classList.remove("hidden");
  $("#setupPanel").classList.add("hidden");
  $("#afSetupPanel").classList.add("hidden");
  document.querySelector('.tab[data-tab="screen"]').classList.remove("hidden");
  ["pipelinePanel","libPanel","resultPanel"].forEach(id=>$("#"+id).classList.add("hidden"));
  $("#afEmpty").classList.remove("hidden"); $("#afBody").classList.add("hidden");
  AF.reset(); NB.clear();
  $("#notebook").innerHTML='<div class="nb-empty">작업을 시작하면 각 단계가 Jupyter 셀처럼 순차 실행됩니다.</div>';
  selected=null; selectedAf=null;
  $("#startBtn").disabled=true; $("#startAfBtn").disabled=true;
  document.querySelectorAll(".target-card").forEach(c=>c.classList.remove("sel"));
  // 첫 탭으로
  activateTab("screen");
  $("#modePanel").scrollIntoView({behavior:"smooth"});
}

buildTargets(); setupTabs();
$("#screenMode").onclick=()=>{$("#modePanel").classList.add("hidden"); $("#setupPanel").classList.remove("hidden");};
$("#afMode").onclick=()=>{$("#modePanel").classList.add("hidden"); $("#afSetupPanel").classList.remove("hidden");};
$("#startBtn").onclick=run;
$("#startAfBtn").onclick=runAlphafold;
$("#backFromScreen").onclick=reset;
$("#backFromAf").onclick=reset;
$("#afAgainBtn").onclick=reset;
$("#againBtn").onclick=reset;
