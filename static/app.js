// app.js — UI 제어 + 실시간 SSE 소비 + 캔버스 애니메이션
"use strict";

const TARGETS = [
  { key:"oncology",   emo:"🧬", label:"항암제",     protein:"EGFR 카이네이즈",   desc:"암세포 증식 신호를 차단" },
  { key:"antiviral",  emo:"🦠", label:"항바이러스제", protein:"바이러스 프로테아제", desc:"바이러스 복제 효소를 억제" },
  { key:"antiinflam", emo:"🔥", label:"항염증제",     protein:"COX-2 효소",        desc:"염증 유발 효소를 선택 억제" },
];

let selected = null;
let es = null;
const $ = s => document.querySelector(s);
const molCards = {}; // code -> element

// ---------- 타깃 카드 ----------
function buildTargets(){
  const grid = $("#targetGrid");
  grid.innerHTML = "";
  TARGETS.forEach(t=>{
    const el = document.createElement("div");
    el.className = "target-card";
    el.innerHTML = `<div class="tick">✔</div>
      <div class="emo">${t.emo}</div>
      <div class="tl">${t.label}</div>
      <div class="tp">🎯 ${t.protein}</div>
      <div class="td">${t.desc}</div>`;
    el.onclick = ()=>{
      document.querySelectorAll(".target-card").forEach(c=>c.classList.remove("sel"));
      el.classList.add("sel");
      selected = t.key;
      $("#startBtn").disabled = false;
    };
    grid.appendChild(el);
  });
}

// ---------- 라이브 라인 차트 ----------
function LineChart(canvas, opts){
  const ctx = canvas.getContext("2d");
  const W = canvas.width, H = canvas.height, pad = 22;
  let pts = [];
  let ymin = opts.ymin, ymax = opts.ymax, autoY = (ymin===undefined);
  const color = opts.color || "#5b8cff";
  const xmax = opts.xmax || 60;
  function draw(){
    ctx.clearRect(0,0,W,H);
    // 격자
    ctx.strokeStyle = "#223"; ctx.lineWidth = 1;
    for(let i=0;i<=4;i++){ const y=pad+(H-2*pad)*i/4; ctx.beginPath(); ctx.moveTo(pad,y); ctx.lineTo(W-6,y); ctx.stroke(); }
    if(pts.length<1) return;
    let lo=ymin, hi=ymax;
    if(autoY){ lo=Math.min(...pts.map(p=>p.y)); hi=Math.max(...pts.map(p=>p.y)); if(hi-lo<1e-6)hi=lo+1; const m=(hi-lo)*0.1; lo-=m; hi+=m; }
    const xm = Math.max(xmax, pts[pts.length-1].x+1);
    const X = x => pad + (W-pad-6)*(x/xm);
    const Y = y => pad + (H-2*pad)*(1-(y-lo)/(hi-lo));
    // 면적
    ctx.beginPath(); ctx.moveTo(X(pts[0].x),H-pad);
    pts.forEach(p=>ctx.lineTo(X(p.x),Y(p.y)));
    ctx.lineTo(X(pts[pts.length-1].x),H-pad); ctx.closePath();
    const g=ctx.createLinearGradient(0,0,0,H); g.addColorStop(0,color+"55"); g.addColorStop(1,color+"00");
    ctx.fillStyle=g; ctx.fill();
    // 선
    ctx.beginPath(); ctx.strokeStyle=color; ctx.lineWidth=2.4; ctx.lineJoin="round";
    pts.forEach((p,i)=> i? ctx.lineTo(X(p.x),Y(p.y)) : ctx.moveTo(X(p.x),Y(p.y)));
    ctx.stroke();
    // 끝점
    const last=pts[pts.length-1];
    ctx.fillStyle=color; ctx.beginPath(); ctx.arc(X(last.x),Y(last.y),4,0,7); ctx.fill();
    // 값
    ctx.fillStyle="#e8edff"; ctx.font="bold 12px sans-serif"; ctx.textAlign="right";
    ctx.fillText(last.y.toFixed(opts.dp||3), W-10, 16);
  }
  return {
    reset(){ pts=[]; draw(); },
    push(x,y){ pts.push({x,y}); if(pts.length>200)pts.shift(); draw(); },
  };
}

let bindChart, toxChart, dockChart;

// ---------- 스테이지 ----------
const STAGE_DEFS = [
  {id:1,name:"학습 데이터 생성"}, {id:2,name:"결합력 신경망 학습"},
  {id:3,name:"독성 분류기 학습"}, {id:4,name:"후보 물질 스크리닝"},
  {id:5,name:"종합 평가·선정"},
];
function buildStages(){
  const box=$("#stages"); box.innerHTML="";
  STAGE_DEFS.forEach(s=>{
    const el=document.createElement("div");
    el.className="stage"; el.id="stg"+s.id;
    el.innerHTML=`<div class="dot">${s.id}</div><div><div class="sname">${s.name}</div><div class="sdet"></div></div>`;
    box.appendChild(el);
  });
}
function setStage(id,detail){
  STAGE_DEFS.forEach(s=>{
    const el=$("#stg"+s.id);
    if(s.id<id){ el.className="stage done"; el.querySelector(".dot").textContent="✓"; }
    else if(s.id===id){ el.className="stage active"; if(detail)el.querySelector(".sdet").textContent=detail; }
    else el.className="stage";
  });
}

// ---------- 후보 카드 ----------
function buildMolecules(mols){
  const grid=$("#molGrid"); grid.innerHTML="";
  $("#libCount").textContent=`(${mols.length}종)`;
  mols.forEach(m=>{
    const f=m.features;
    const el=document.createElement("div");
    el.className="mol";
    el.innerHTML=`<div class="badge">완료</div>
      <div class="mol-ic">💊</div>
      <div class="mcode">${m.code}</div>
      <div class="mnick">${m.nick}</div>
      <div class="mrow"><span>분자량</span><b>${f["분자량(MW)"]}</b></div>
      <div class="mrow"><span>지용성 logP</span><b>${f["지용성(logP)"]}</b></div>
      <div class="mrow"><span>극성면적</span><b>${f["극성표면적(TPSA)"]}</b></div>
      <div class="pred">
        <div style="display:flex;justify-content:space-between"><span>결합력</span><b class="pb-bind">–</b></div>
        <div class="pbar"><i class="bi-bind" style="width:0;background:#36e0c8"></i></div>
        <div style="display:flex;justify-content:space-between"><span>독성위험</span><b class="pb-tox">–</b></div>
        <div class="pbar"><i class="bi-tox" style="width:0;background:#ff6b8b"></i></div>
      </div>`;
    grid.appendChild(el);
    molCards[m.code]=el;
  });
}

// ---------- 메인 실행 ----------
function run(){
  $("#setupPanel").classList.add("hidden");
  ["pipelinePanel","libPanel"].forEach(id=>$("#"+id).classList.remove("hidden"));
  $("#resultPanel").classList.add("hidden");
  buildStages();
  const t=TARGETS.find(x=>x.key===selected);
  $("#targetChip").textContent=`${t.emo} ${t.label}`;

  bindChart = LineChart($("#bindLoss"), {color:"#36e0c8", xmax:60, dp:4});
  toxChart  = LineChart($("#toxLoss"),  {color:"#ff6b8b", xmax:40, dp:4});
  dockChart = LineChart($("#dockCanvas"),{color:"#5b8cff", xmax:30, dp:3});
  bindChart.reset(); toxChart.reset(); dockChart.reset();

  if(es) es.close();
  es = new EventSource(`/api/run?target=${selected}`);

  es.onmessage = (e)=>{
    const d = JSON.parse(e.data);
    handle(d);
  };
  es.addEventListener("done", ()=>{ es.close(); });
  es.onerror = ()=>{ /* 종료시 자연 발생 */ };
}

function handle(d){
  switch(d.type){
    case "candidates":
      buildMolecules(d.molecules);
      break;
    case "stage":
      setStage(d.id, d.detail);
      break;
    case "train":
      if(d.model==="binding") bindChart.push(d.epoch, d.loss);
      else toxChart.push(d.epoch, d.loss);
      break;
    case "scored": {
      const el=molCards[d.code];
      if(el){
        el.classList.add("scoring","scored");
        // 이전 scoring 표시 제거
        Object.values(molCards).forEach(c=>{ if(c!==el)c.classList.remove("scoring"); });
        el.querySelector(".pb-bind").textContent="pIC50 "+d.binding;
        el.querySelector(".pb-tox").textContent=Math.round(d.tox*100)+"%";
        el.querySelector(".bi-bind").style.width=Math.min(100,(d.binding-3.5)/6*100)+"%";
        el.querySelector(".bi-tox").style.width=(d.tox*100)+"%";
        el.scrollIntoView({block:"nearest",behavior:"smooth"});
      }
      break;
    }
    case "dock":
      $("#dockWho").textContent = findNick(d.code);
      if(d.step===0) dockChart.reset();
      dockChart.push(d.step, d.best);
      break;
    case "dock_done":
      break;
    case "final":
      showFinal(d);
      break;
  }
}
function findNick(code){
  const el=molCards[code];
  return el? el.querySelector(".mnick").textContent+" ("+code+")" : code;
}

// ---------- 최종 결과 ----------
function showFinal(d){
  setStage(6); // 모두 done
  $("#resultPanel").classList.remove("hidden");
  const w=d.winner;
  const SCOLORS={ "결합력":"#36e0c8","안전성":"#4ade80","도킹적합":"#5b8cff","약물성":"#ffd166" };

  $("#winner").innerHTML=`
    <div class="wmedal">🏆</div>
    <div class="winfo">
      <div class="wtag">최적 후보 물질</div>
      <div class="wname">${w.nick}</div>
      <div class="wcode">${w.code} · 예측 결합력 pIC50 ${w.binding} · 독성 ${Math.round(w.tox*100)}% · 도킹 ${w.dock} kcal/mol</div>
      <ul class="reasons">${d.reasons.map(r=>`<li>${r}</li>`).join("")}</ul>
    </div>
    <div class="wscore"><div class="big">${(w.composite*100).toFixed(0)}</div><div class="lbl">종합점수</div></div>`;

  const tbl=$("#rankTable"); tbl.innerHTML="";
  d.ranking.forEach(r=>{
    const sc=r.scores;
    const break_=Object.keys(sc).map(k=>
      `<span title="${k} ${(sc[k]*100).toFixed(0)}"><i style="height:${sc[k]*100}%;background:${SCOLORS[k]}"></i></span>`).join("");
    const el=document.createElement("div");
    el.className="rrow"+(r.rank===1?" top":"");
    el.innerHTML=`<div class="rk">${r.rank===1?"🥇":r.rank===2?"🥈":r.rank===3?"🥉":r.rank}</div>
      <div class="rname"><b>${r.nick}</b><small>${r.code}</small></div>
      <div class="rcomp">${(r.composite*100).toFixed(1)}</div>
      <div class="rbreak">${break_}</div>`;
    tbl.appendChild(el);
  });
  $("#resultPanel").scrollIntoView({behavior:"smooth"});
}

// ---------- 다시 ----------
function reset(){
  if(es) es.close();
  ["pipelinePanel","libPanel","resultPanel"].forEach(id=>$("#"+id).classList.add("hidden"));
  $("#setupPanel").classList.remove("hidden");
  $("#setupPanel").scrollIntoView({behavior:"smooth"});
}

// ---------- 초기화 ----------
buildTargets();
$("#startBtn").onclick = run;
$("#againBtn").onclick = reset;
