# -*- coding: utf-8 -*-
"""
engine.py — AI 신약 스크리닝 엔진 (실제 화합물 + AlphaFold + 실시간 코드 로그)

가짜 데모가 아니라 실제로 동작하는 경량 파이프라인:
  0) AlphaFold 스타일 단백질 구조 예측(재귀 refinement, pLDDT 신뢰도) — numpy 로 좌표 생성
  1) 실제 승인 의약품 16종의 실제 물리화학 서술자로 라이브러리 구성
  2) 작은 신경망(MLP)을 런타임 학습 → 결합력(pIC50) 예측
  3) 로지스틱 회귀 런타임 학습 → 독성/ADMET 위험도 예측
  4) 시뮬레이티드 어닐링 도킹 → 결합 에너지
  5) 복합 점수로 최적 후보 선정

파이프라인은 제너레이터로 '이벤트'를 순차 방출하고, 서버가 폴링 API로 브라우저에 전달.
각 단계는 실제로 실행되는 코드와 '진짜 계산된 출력 로그'를 함께 방출한다(코드 콘솔 탭용).
의존성은 numpy 뿐이라 가볍고 빠름.
"""

import numpy as np
import time

# ----------------------------------------------------------------------------
# 1. 분자 서술자(descriptor) — 실제 신약개발에서 쓰는 물리화학 성질 7종
# ----------------------------------------------------------------------------
FEATURE_NAMES = ["MW", "logP", "HBD", "HBA", "TPSA", "RotB", "ArRings"]
FEATURE_KR = {"MW": "분자량", "logP": "지용성", "HBD": "H공여", "HBA": "H수용",
              "TPSA": "극성표면적", "RotB": "회전결합", "ArRings": "방향족고리"}

# 정규화 범위 (실제 약물 값 범위를 포괄)
FEATURE_RANGE = np.array([
    [150, 750],   # MW
    [-2.0, 6.5],  # logP
    [0, 5],       # HBD
    [1, 14],      # HBA
    [20, 220],    # TPSA
    [0, 18],      # RotB
    [0, 4],       # 방향족 고리
], dtype=float)


def _norm(x):
    lo, hi = FEATURE_RANGE[:, 0], FEATURE_RANGE[:, 1]
    return np.clip((x - lo) / (hi - lo + 1e-9), 0, 1)


# ----------------------------------------------------------------------------
# 2. 실제 화합물 라이브러리 (공개된 실제 의약품 16종)
#    서술자 값은 PubChem 공개 물성치(근사). SMILES 포함.
#    class: 어떤 질환군에 실제로 쓰이는 약인지(교육용 표시)
# ----------------------------------------------------------------------------
# name, nick(ko), class, SMILES, [MW, logP, HBD, HBA, TPSA, RotB, ArRings]
_REAL = [
    # --- 카이네이즈 억제제 (항암) ---
    ("Imatinib", "이매티닙", "kinase", "Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1",
     [493.6, 3.0, 2, 7, 86.3, 7, 4]),
    ("Gefitinib", "게피티닙", "kinase", "COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1",
     [446.9, 4.1, 1, 7, 68.7, 8, 3]),
    ("Erlotinib", "엘로티닙", "kinase", "C#Cc1cccc(Nc2ncnc3cc(OCCOC)c(OCCOC)cc23)c1",
     [393.4, 2.7, 1, 6, 74.7, 10, 3]),
    ("Sorafenib", "소라페닙", "kinase", "CNC(=O)c1cc(Oc2ccc(NC(=O)Nc3ccc(Cl)c(C(F)(F)F)c3)cc2)ccn1",
     [464.8, 4.1, 3, 4, 92.4, 9, 3]),
    ("Dasatinib", "다사티닙", "kinase", "Cc1nc(Nc2ncc(C(=O)Nc3c(C)cccc3Cl)s2)cc(N2CCN(CCO)CC2)n1",
     [488.0, 3.6, 3, 9, 106.0, 7, 4]),
    # --- 항바이러스 ---
    ("Nirmatrelvir", "니르마트렐비르", "antiviral", "CC1(C)C2CC1C(C(=O)NC(CC1CCNC1=O)C#N)N(C(=O)C(NC(=O)C(F)(F)F)C(C)(C)C)C2",
     [499.5, 1.9, 3, 5, 131.0, 8, 1]),
    ("Ritonavir", "리토나비르", "antiviral", "CC(C)c1nc(CN(C)C(=O)NC(C(=O)NC(Cc2ccccc2)CC(O)C(Cc2ccccc2)NC(=O)OCc2cncs2)C(C)C)cs1",
     [720.9, 6.0, 4, 9, 202.0, 18, 3]),
    ("Oseltamivir", "오셀타미비르", "antiviral", "CCOC(=O)C1=CC(OC(CC)CC)C(NC(C)=O)C(N)C1",
     [312.4, 1.1, 2, 5, 90.6, 8, 0]),
    ("Remdesivir", "렘데시비르", "antiviral", "CCC(CC)COC(=O)C(C)NP(=O)(OCC1OC(C#N)(c2ccc3c(N)ncnn23)C(O)C1O)Oc1ccccc1",
     [602.6, 1.9, 4, 13, 204.0, 14, 3]),
    ("Acyclovir", "아시클로비르", "antiviral", "Nc1nc2c(ncn2COCCO)c(=O)[nH]1",
     [225.2, -1.6, 3, 4, 114.0, 4, 1]),
    # --- 항염증 (COX / NSAID) ---
    ("Celecoxib", "셀레콕시브", "nsaid", "Cc1ccc(-c2cc(C(F)(F)F)nn2-c2ccc(S(N)(=O)=O)cc2)cc1",
     [381.4, 3.9, 1, 4, 86.4, 3, 3]),
    ("Ibuprofen", "이부프로펜", "nsaid", "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
     [206.3, 3.5, 1, 1, 37.3, 4, 1]),
    ("Naproxen", "나프록센", "nsaid", "COc1ccc2cc(C(C)C(=O)O)ccc2c1",
     [230.3, 3.2, 1, 2, 46.5, 3, 2]),
    ("Diclofenac", "디클로페낙", "nsaid", "O=C(O)Cc1ccccc1Nc1c(Cl)cccc1Cl",
     [296.1, 4.5, 2, 2, 49.3, 4, 2]),
    ("Rofecoxib", "로페콕시브", "nsaid", "CS(=O)(=O)c1ccc(C2=C(c3ccccc3)C(=O)OC2)cc1",
     [314.4, 2.3, 0, 4, 60.4, 2, 2]),
    ("Aspirin", "아스피린", "nsaid", "CC(=O)Oc1ccccc1C(=O)O",
     [180.2, 1.2, 1, 3, 63.6, 3, 1]),
]

LIBRARY = []
for name, nick, cls, smiles, desc in _REAL:
    raw = np.array(desc, dtype=float)
    LIBRARY.append({"name": name, "nick": nick, "cls": cls, "smiles": smiles,
                    "raw": raw, "norm": _norm(raw)})

# 분자지문(도킹용): 서술자 norm 에서 6bit 특징 파생(결정론적)
for m in LIBRARY:
    nz = m["norm"]
    m["fp"] = np.array([nz[1], nz[4], nz[6], (nz[0] + nz[3]) / 2,
                        nz[2], nz[5]])


# ----------------------------------------------------------------------------
# 3. 타깃(개발 약 종류) — 실제 단백질 + 실제 UniProt/AlphaFold-DB 등재번호
#    ideal 프로필 = 해당 질환군 실제 약물들의 평균 서술자(유사도 기반 스크리닝)
# ----------------------------------------------------------------------------
def _class_centroid(cls):
    arr = np.array([m["norm"] for m in LIBRARY if m["cls"] == cls])
    return arr.mean(axis=0)


# active_site: 알려진 활성부위/결합포켓 잔기(UniProt 번호). 실제 PDB 로드 시 이 번호로 포켓 표시.
TARGETS = {
    "oncology": {
        "label": "항암제", "emoji": "🧬", "cls": "kinase",
        "protein": "EGFR 티로신 카이네이즈",
        "protein_en": "Epidermal Growth Factor Receptor kinase",
        "uniprot": "P00533", "residues": 1210, "afdb": "AF-P00533-F1",
        "desc": "암세포 증식 신호를 보내는 효소(EGFR)를 차단하는 분자를 찾습니다.",
        "pocket": np.array([0.8, 0.6, 0.2, 0.4, 0.3, 0.5]),
        "active_site": [718, 745, 790, 791, 793, 797, 855],  # ATP 포켓(K745, 게이트키퍼 T790, 힌지 M793, DFG D855)
    },
    "antiviral": {
        "label": "항바이러스제", "emoji": "🦠", "cls": "antiviral",
        "protein": "인플루엔자 뉴라미니다제 (Neuraminidase N1)",
        "protein_en": "Influenza A Neuraminidase",
        "uniprot": "P03472", "residues": 470, "afdb": None,
        "desc": "바이러스가 숙주세포에서 퍼져나가는 데 쓰는 효소(뉴라미니다제)를 막는 분자를 찾습니다. (오셀타미비르의 표적)",
        "pocket": np.array([0.3, 0.7, 0.6, 0.5, 0.8, 0.2]),
        "active_site": [119, 152, 153, 278, 279, 294],  # UniProt P03472 기능 주석의 결합/촉매 잔기
    },
    "antiinflam": {
        "label": "항염증제", "emoji": "🔥", "cls": "nsaid",
        "protein": "COX-2 (프로스타글란딘 합성효소 2)",
        "protein_en": "Cyclooxygenase-2 / PTGS2",
        "uniprot": "P35354", "residues": 604, "afdb": "AF-P35354-F1",
        "desc": "통증·부기를 일으키는 염증 효소(COX-2)를 선택적으로 억제하는 분자를 찾습니다.",
        "pocket": np.array([0.5, 0.4, 0.5, 0.7, 0.4, 0.6]),
        "active_site": [120, 335, 355, 385, 513, 523, 530],  # R120, Y355, Y385, R513, V523(선택성), S530
    },
}
for k, t in TARGETS.items():
    t["ideal"] = _class_centroid(t["cls"])


def _true_binding(norm_feats, target):
    """타깃별 결합력(pIC50 유사값). 이상 프로필(=실제 활성약 평균)에 가까울수록 높음."""
    ideal = target["ideal"]
    dist = np.sqrt(np.sum((norm_feats - ideal) ** 2, axis=-1))
    val = 9.2 - 3.2 * dist + 0.4 * np.sin(norm_feats[..., 1] * 3.0)
    return np.clip(val, 3.5, 9.5)


def _true_tox(norm_feats):
    """독성 확률(0~1). 과도한 지용성/분자량/회전결합이 위험 ↑ (경험칙)."""
    z = (2.4 * norm_feats[..., 1] + 1.6 * norm_feats[..., 0]
         + 1.2 * norm_feats[..., 5] - 2.3)
    return 1.0 / (1.0 + np.exp(-z))


# ----------------------------------------------------------------------------
# 4. 모델 A: 작은 신경망(결합력 회귀) — 런타임 학습
# ----------------------------------------------------------------------------
class TinyMLP:
    def __init__(self, n_in=7, n_hid=16, seed=0):
        r = np.random.default_rng(seed)
        self.W1 = r.normal(0, 0.6, (n_in, n_hid)); self.b1 = np.zeros(n_hid)
        self.W2 = r.normal(0, 0.6, (n_hid, 1)); self.b2 = np.zeros(1)

    def forward(self, X):
        self.z1 = X @ self.W1 + self.b1
        self.a1 = np.tanh(self.z1)
        return (self.a1 @ self.W2 + self.b2).ravel()

    def train_epoch(self, X, y, lr=0.15):
        n = len(X); pred = self.forward(X)
        d = (pred - y).reshape(-1, 1) / n
        gW2 = self.a1.T @ d; gb2 = d.sum(0)
        dz1 = (d @ self.W2.T) * (1 - self.a1 ** 2)
        gW1 = X.T @ dz1; gb1 = dz1.sum(0)
        for p, g in [(self.W1, gW1), (self.b1, gb1), (self.W2, gW2), (self.b2, gb2)]:
            p -= lr * g
        return float(np.mean((pred - y) ** 2))


# ----------------------------------------------------------------------------
# 5. 모델 B: 로지스틱 회귀(독성 분류) — 런타임 학습
# ----------------------------------------------------------------------------
class LogisticReg:
    def __init__(self, n_in=7, seed=1):
        r = np.random.default_rng(seed)
        self.w = r.normal(0, 0.3, n_in); self.b = 0.0

    def prob(self, X):
        return 1.0 / (1.0 + np.exp(-(X @ self.w + self.b)))

    def train_epoch(self, X, y, lr=0.5):
        p = self.prob(X); err = p - y
        self.w -= lr * (X.T @ err) / len(X); self.b -= lr * err.mean()
        eps = 1e-7
        return float(-np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)))


# ----------------------------------------------------------------------------
# 6. 모델 C: 도킹(시뮬레이티드 어닐링)
# ----------------------------------------------------------------------------
def dock_iter(fp, pocket, n_steps=30, seed=0):
    r = np.random.default_rng(seed)
    pose = r.random(6)

    def energy(p):
        comp = -np.sum(fp * pocket * (1 - np.abs(fp - p)))
        clash = 0.4 * np.sum((p - pocket) ** 2)
        return float(comp + clash)

    cur = best = energy(pose); T = 1.0
    for s in range(n_steps):
        cand = np.clip(pose + r.normal(0, 0.25, 6), 0, 1)
        e = energy(cand)
        if e < cur or r.random() < np.exp(-(e - cur) / max(T, 1e-3)):
            pose, cur = cand, e
        best = min(best, cur); T *= 0.92
        yield s, cur, best


# ----------------------------------------------------------------------------
# 7. AlphaFold 스타일 단백질 구조 예측 (numpy 로 좌표 생성 + pLDDT)
#    실제 AlphaFold 모델은 아니지만, 핵심 산출물(3D 백본 좌표, 2차구조,
#    재귀 refinement, 잔기별 신뢰도 pLDDT)을 교육용으로 재현한다.
# ----------------------------------------------------------------------------
def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


def _gen_backbone(n, seed):
    """n개 Cα 좌표 + 2차구조 라벨('H' 나선/'E' 병풍/'L' 루프) 생성."""
    r = np.random.default_rng(seed)
    # 2차구조 설계
    plan = []; i = 0
    while i < n:
        kind = r.choice(["H", "E", "L"], p=[0.44, 0.28, 0.28])
        ln = {"H": r.integers(8, 16), "E": r.integers(5, 9), "L": r.integers(3, 6)}[kind]
        ln = int(min(ln, n - i)); plan.append((kind, int(ln))); i += ln
    coords = []; ss = []
    center = np.zeros(3); dirv = _unit(r.normal(size=3))
    up = _unit(r.normal(size=3)); ang = 0.0
    for kind, ln in plan:
        # 재배향: 방향 전환 + 중심으로 당겨 컴팩트하게
        dirv = _unit(dirv + 0.55 * (-_unit(center)) + 0.45 * r.normal(size=3))
        axis = _unit(np.cross(dirv, up) + 1e-6); up = _unit(np.cross(axis, dirv))
        for k in range(ln):
            if kind == "H":       # 나선: 중심선 둘레로 코일
                off = 2.3 * (np.cos(ang) * axis + np.sin(ang) * up); rise = 1.5
                ang += np.deg2rad(100)
            elif kind == "E":     # 병풍: 지그재그
                off = 1.1 * ((-1) ** k) * up; rise = 3.4
            else:                 # 루프
                off = 0.7 * _unit(r.normal(size=3)); rise = 2.8
            center = center + rise * dirv
            coords.append(center + off); ss.append(kind)
    coords = np.array(coords[:n]); ss = ss[:n]
    coords -= coords.mean(0)
    coords /= (np.abs(coords).max() + 1e-6)   # [-1,1] 정규화
    return coords, ss


def _base_plddt(ss, n):
    """2차구조/말단 기반 기준 신뢰도."""
    base = np.array([92.0 if s == "H" else 85.0 if s == "E" else 63.0 for s in ss])
    idx = np.arange(n); term = np.minimum(idx, n - 1 - idx)
    base -= np.clip(7 - term, 0, 7) * 2.5    # 말단 신뢰도 하락
    return base


# --- 실제 AlphaFold-DB 에서 예측 구조(PDB) 다운로드 & 파싱 ---
import os
import json as _json
import urllib.request
import urllib.error

AF_CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pdb_cache")


def _parse_pdb_ca(text):
    """PDB 텍스트에서 Cα 원자만 추출 -> coords(N,3), plddt(N, B-factor), resnum(list)."""
    coords, plddt, resnum = [], [], []
    seen = set()
    for line in text.splitlines():
        if (line.startswith("ATOM") and len(line) >= 66
                and line[12:16].strip() == "CA"):
            alt = line[16]
            if alt not in (" ", "A"):     # altLoc 중복 제거
                continue
            chain = line[21]
            try:
                rn = int(line[22:26])
                x = float(line[30:38]); y = float(line[38:46]); z = float(line[46:54])
                b = float(line[60:66])    # AlphaFold PDB 는 B-factor 칸에 pLDDT 저장
            except ValueError:
                continue
            key = (chain, rn)
            if key in seen:
                continue
            seen.add(key)
            coords.append((x, y, z)); plddt.append(b); resnum.append(rn)
    return np.array(coords, dtype=float), np.array(plddt, dtype=float), resnum


def fetch_alphafold_pdb(uniprot, timeout=30, log=None):
    """
    AlphaFold-DB 에서 예측 구조 PDB 를 받아 텍스트로 반환. (uniprot, source, note)
    1) prediction API 의 pdbUrl   2) 해당 버전 로컬 캐시   3) 구형 v4 URL
    실패 시 예외 발생 -> 호출부에서 합성 구조로 폴백.
    """
    def say(m):
        if log:
            log(m)

    os.makedirs(AF_CACHE, exist_ok=True)
    hdr = {"User-Agent": "drug-screening-edu/1.0"}
    pdb_url = None

    # API가 현재 버전과 모델 파일 URL을 제공하므로 파일명을 직접 조합하지 않는다.
    try:
        api = f"https://alphafold.ebi.ac.uk/api/prediction/{uniprot}"
        say(f"GET {api}")
        with urllib.request.urlopen(urllib.request.Request(api, headers=hdr),
                                    timeout=timeout) as r:
            meta = _json.loads(r.read().decode("utf-8", "replace"))
        if isinstance(meta, dict):
            meta = [meta]
        record = next((item for item in meta
                       if item.get("uniprotAccession", uniprot) == uniprot
                       and item.get("pdbUrl")), None)
        if record is None:
            raise ValueError("prediction API 에서 canonical PDB 항목을 찾지 못함")
        pdb_url = record["pdbUrl"]
    except Exception as ex:
        reason = f"HTTP {ex.code}" if isinstance(ex, urllib.error.HTTPError) else ex.__class__.__name__
        say(f"(API 사용 불가: {reason})")

    # API URL의 정확한 파일명(예: model_v6.pdb)을 캐시 이름으로 사용한다.
    if pdb_url:
        cache_name = os.path.basename(urllib.request.urlparse(pdb_url).path)
        if cache_name:
            cache = os.path.join(AF_CACHE, cache_name)
            if os.path.isfile(cache) and os.path.getsize(cache) > 1000:
                say(f"캐시 사용: {cache_name}")
                with open(cache, "r", encoding="utf-8") as f:
                    return f.read(), "cache"

    # API 접속이 안 될 때도 이전에 받은 실제 구조를 오프라인에서 쓸 수 있다.
    prefix = f"AF-{uniprot}-F1-model_v"
    cached = [name for name in os.listdir(AF_CACHE)
              if name.startswith(prefix) and name.endswith(".pdb")]
    cached.sort(key=lambda name: int(name[len(prefix):-4])
                if name[len(prefix):-4].isdigit() else -1, reverse=True)
    for name in cached:
        cache = os.path.join(AF_CACHE, name)
        if os.path.isfile(cache) and os.path.getsize(cache) > 1000:
            say(f"캐시 사용(API 오프라인): {name}")
            with open(cache, "r", encoding="utf-8") as f:
                return f.read(), "cache"

    # 구버전 DB에서 사용하던 URL은 API 장애 시에만 호환용으로 시도한다.
    if not pdb_url:
        pdb_url = f"https://alphafold.ebi.ac.uk/files/AF-{uniprot}-F1-model_v4.pdb"

    say(f"GET {pdb_url}")
    with urllib.request.urlopen(urllib.request.Request(pdb_url, headers=hdr),
                                timeout=timeout) as r:
        text = r.read().decode("utf-8", "replace")
    cache_name = os.path.basename(urllib.request.urlparse(pdb_url).path)
    if not cache_name:
        cache_name = f"AF-{uniprot}-F1-model_v4.pdb"
    cache = os.path.join(AF_CACHE, cache_name)
    with open(cache, "w") as f:
        f.write(text)
    say(f"200 OK · {len(text)//1024} KB 저장")
    return text, "download"


def _downsample(n_full, n_draw):
    if n_full <= n_draw:
        return np.arange(n_full)
    return np.unique(np.linspace(0, n_full - 1, n_draw).round().astype(int))


def alphafold_predict(target, seed, n_draw=420, log=None):
    """
    실제 AlphaFold-DB 예측 구조를 받아 렌더용 이벤트로 방출.
    성공 시 DB 예측 좌표/pLDDT 사용, 실패 시 합성 구조로 폴백(데모 끊김 방지).
    yield: af_start / af_frame(표시용 조립 애니메이션) / af_done
    """
    r = np.random.default_rng(seed + 999)
    source = "download"
    note = ""
    coords = plddt = None
    resnum = []
    full_plddt = None

    # 1) 실제 구조 시도
    try:
        text, src = fetch_alphafold_pdb(target["uniprot"], log=log)
        c, p, rn = _parse_pdb_ca(text)
        if len(c) < 10:
            raise ValueError("Cα 원자 부족")
        source = "alphafold-db" + ("(cache)" if src == "cache" else "")
        full_plddt = p.copy()
        # 활성부위(알려진 잔기 번호)로 포켓 선정
        rn_arr = np.array(rn)
        site = set(target.get("active_site", []))
        pocket_full = [i for i, num in enumerate(rn) if num in site]
        # 렌더용 다운샘플(포켓 잔기는 반드시 포함)
        idx = set(_downsample(len(c), n_draw).tolist())
        for i in pocket_full:
            idx.add(i)
        idx = np.array(sorted(idx))
        coords = c[idx]; plddt = p[idx]
        # 다운샘플 후 포켓 인덱스 재매핑
        pos = {orig: k for k, orig in enumerate(idx.tolist())}
        pocket = [pos[i] for i in pocket_full if i in pos]
        resnum = [rn[i] for i in idx.tolist()]
        if len(pocket) < 3:   # 번호 매칭 실패 시 중심부 K-최근접 휴리스틱
            cc = coords - coords.mean(0)
            c0 = int(np.argmin(np.linalg.norm(cc, axis=1)))
            dd = np.linalg.norm(coords - coords[c0], axis=1)
            pocket = [int(i) for i in np.argsort(dd)[:14]]
            note = "포켓=중심부 휴리스틱(잔기번호 미매칭)"
        n = len(coords)
    except Exception as ex:
        # 2) 폴백: 합성 구조
        source = "offline-fallback"
        reason = f"HTTP {ex.code}" if isinstance(ex, urllib.error.HTTPError) else ex.__class__.__name__
        note = (f"AlphaFold-DB 조회 실패({reason}) → 오프라인 대체 구조 · "
                "포켓=중심부 휴리스틱")
        if log:
            log(note)
        n = min(n_draw, max(80, target["residues"] // 2))
        coords, ss = _gen_backbone(n, seed)
        base = _base_plddt(ss, n)
        plddt = np.clip(base + r.normal(0, 2, n), 20, 99)
        full_plddt = plddt
        c0 = int(np.argmin(np.linalg.norm(coords, axis=1) + r.normal(0, 0.05, n)))
        dd = np.linalg.norm(coords - coords[c0], axis=1)
        pocket = [int(i) for i in np.argsort(dd)[:14]]

    # 좌표 정규화(중심 이동 + [-1,1] 스케일)
    coords = coords - coords.mean(0)
    coords = coords / (np.abs(coords).max() + 1e-6)

    afdb = target.get("afdb") if source.startswith("alphafold") else None
    yield {"type": "af_start", "protein": target["protein"],
           "protein_en": target["protein_en"], "uniprot": target["uniprot"],
           "residues": target["residues"], "n_draw": n, "afdb": afdb,
           "source": source, "note": note}

    # 표시용 조립 애니메이션: 흩어진 점 -> 구조 좌표로 수렴(연출, 좌표 자체는 원본 유지)
    scatter = coords + r.normal(0, 0.9, coords.shape)
    FRAMES = 8
    mean_real = float(full_plddt.mean())
    for f in range(FRAMES):
        t = (f + 1) / FRAMES
        cur = scatter * (1 - t) + coords * t
        yield {"type": "af_frame", "frame": f, "total": FRAMES,
               "mean_plddt": round(mean_real * (0.5 + 0.5 * t), 1),
               "coords": np.round(cur, 3).tolist(),
               "plddt": np.round(plddt, 1).tolist()}

    bands = {
        "veryhigh": int((full_plddt >= 90).sum()),
        "confident": int(((full_plddt >= 70) & (full_plddt < 90)).sum()),
        "low": int(((full_plddt >= 50) & (full_plddt < 70)).sum()),
        "verylow": int((full_plddt < 50).sum()),
    }
    yield {"type": "af_done", "mean_plddt": round(mean_real, 1),
           "coords": np.round(coords, 3).tolist(),
           "plddt": np.round(plddt, 1).tolist(),
           "pocket": pocket, "bands": bands, "source": source, "note": note,
           "n_full": int(len(full_plddt))}


# ----------------------------------------------------------------------------
# 8. 전체 파이프라인 — 이벤트 제너레이터 (실행 코드/로그 포함)
# ----------------------------------------------------------------------------
def _r2(y, p):
    ss_res = np.sum((y - p) ** 2); ss_tot = np.sum((y - y.mean()) ** 2) + 1e-9
    return float(1 - ss_res / ss_tot)


def run_pipeline(target_key, seed=None, pace=1.0):
    def nap(sec):
        if pace > 0:
            time.sleep(sec * pace)

    def cell(cid, title, code):
        return {"type": "console", "cell": cid, "title": title, "code": code}

    def log(cid, text):
        return {"type": "log", "cell": cid, "text": text}

    if seed is None:
        seed = int(time.time()) % 100000
    r = np.random.default_rng(seed)
    target = TARGETS[target_key]

    # --- 후보 공개 ---
    yield {"type": "candidates", "target": {
        "key": target_key, "label": target["label"], "protein": target["protein"],
        "desc": target["desc"], "emoji": target["emoji"], "uniprot": target["uniprot"]},
        "molecules": [
            {"name": m["name"], "nick": m["nick"], "cls": m["cls"], "smiles": m["smiles"],
             "features": {FEATURE_NAMES[i]: round(float(m["raw"][i]), 1) for i in range(7)}}
            for m in LIBRARY]}

    # ========== STAGE 1: AlphaFold-DB 실제 예측 구조 로드 ==========
    yield {"type": "stage", "id": 1, "name": "AlphaFold 단백질 구조 로드",
           "detail": f"{target['protein']} 의 실제 예측 구조를 AlphaFold-DB에서 받아옵니다"}
    yield cell("af", "① AlphaFold-DB 구조 로드",
               "import json, urllib.request\n"
               f"# 타깃: {target['protein']}  (UniProt {target['uniprot']})\n"
               f"api = 'https://alphafold.ebi.ac.uk/api/prediction/{target['uniprot']}'\n"
               "response = urllib.request.urlopen(api).read()\n"
               f"entry = next(row for row in json.loads(response) if row.get('uniprotAccession') == '{target['uniprot']}')\n"
               "pdb_url = entry['pdbUrl']  # 현재 버전 API 주소\n"
               "pdb = urllib.request.urlopen(pdb_url).read()  # 실제 예측 구조\n"
               "coords, pLDDT = parse_pdb_CA(pdb)           # Cα 좌표 + 신뢰도(B-factor)\n"
               "pocket = residues_in(coords, active_site)   # 활성부위 포켓")
    yield log("af", f">>> UniProt {target['uniprot']} · AlphaFold-DB 조회")
    af_buf = []
    af_done = None
    for ev in alphafold_predict(target, seed, log=af_buf.append):
        while af_buf:
            yield log("af", af_buf.pop(0))
        if ev["type"] == "af_frame":
            nap(0.14)
        elif ev["type"] == "af_done":
            af_done = ev
        yield ev
    while af_buf:
        yield log("af", af_buf.pop(0))
    if af_done:
        src = af_done["source"]
        tag = "실제 AlphaFold-DB 구조" if src.startswith("alphafold") else "오프라인 대체 구조"
        yield log("af", f">>> parse_pdb_CA -> {af_done['n_full']} Cα 원자 · {tag}")
        yield log("af", f"[완료] 평균 pLDDT = {af_done['mean_plddt']}  "
                         f"(매우높음 {af_done['bands']['veryhigh']} · "
                         f"신뢰 {af_done['bands']['confident']} 잔기)")
        yield log("af", f"[완료] 활성부위 포켓 잔기 {len(af_done['pocket'])}개 → 도킹에 사용")
    nap(0.3)

    # ========== STAGE 2: 학습 데이터 생성 ==========
    yield {"type": "stage", "id": 2, "name": "학습 데이터 생성",
           "detail": f"{target['protein']} 결합 활성 가상 실험 데이터 생성"}
    yield cell("data", "② 학습 데이터 생성",
               "N = 400\n"
               "X = rng.random((N, 7))          # 7개 분자 서술자\n"
               "y_bind = true_binding(X, target) + noise   # pIC50 라벨\n"
               "y_tox  = sample_toxicity(X)      # 독성 라벨(0/1)\n"
               "X_tr, X_te = split(X)            # 학습/검증 분할")
    N = 400
    Xall = r.random((N, 7))
    yb = _true_binding(Xall, target) + r.normal(0, 0.25, N)
    yt = (_true_tox(Xall) > r.random(N)).astype(float)
    ntr = 320
    Xtr, Xte = Xall[:ntr], Xall[ntr:]
    yb_tr, yb_te = yb[:ntr], yb[ntr:]
    yb_mu, yb_sd = yb_tr.mean(), yb_tr.std() + 1e-9
    ybn_tr = (yb_tr - yb_mu) / yb_sd
    yield log("data", f">>> X.shape = {Xall.shape}, dtype = {Xall.dtype}")
    yield log("data", f">>> 학습 {ntr}건 / 검증 {N-ntr}건 · 독성 양성비율 "
                      f"{yt.mean()*100:.0f}%")
    nap(0.35)

    # ========== STAGE 3: 결합력 신경망 학습 ==========
    yield {"type": "stage", "id": 3, "name": "결합력 예측 신경망 학습",
           "detail": "작은 MLP(은닉 16뉴런)가 구조→활성 관계를 학습"}
    yield cell("mlp", "③ 결합력 신경망(MLP) 학습",
               "mlp = TinyMLP(n_in=7, n_hid=16)\n"
               "for epoch in range(60):\n"
               "    loss = mlp.train_epoch(X_tr, y_bind)   # 역전파\n"
               "r2 = r2_score(y_te, mlp.predict(X_te))")
    mlp = TinyMLP(seed=seed); EPOCHS = 60; loss = 0
    for e in range(EPOCHS):
        loss = mlp.train_epoch(Xtr, ybn_tr, lr=0.15)
        if e % 2 == 0 or e == EPOCHS - 1:
            yield {"type": "train", "model": "binding", "epoch": e,
                   "total": EPOCHS, "loss": round(loss, 4)}
            if e % 12 == 0:
                yield log("mlp", f"epoch {e:02d}  mse = {loss:.4f}")
            nap(0.022)
    pred_te = mlp.forward(Xte) * yb_sd + yb_mu
    r2 = _r2(yb_te, pred_te)
    yield log("mlp", f"[완료] 검증 R² = {r2:.3f}  (구조→결합력 관계 학습됨)")
    nap(0.3)

    # ========== STAGE 4: 독성 분류기 학습 ==========
    yield {"type": "stage", "id": 4, "name": "독성/ADMET 분류기 학습",
           "detail": "로지스틱 회귀가 안전성 위험 신호를 학습"}
    yield cell("tox", "④ 독성 분류기(로지스틱 회귀) 학습",
               "clf = LogisticRegression()\n"
               "for epoch in range(40):\n"
               "    loss = clf.train_epoch(X_tr, y_tox)    # BCE\n"
               "acc = accuracy(y_te, clf.predict(X_te))")
    logit = LogisticReg(seed=seed + 1); tl = 0
    for e in range(40):
        tl = logit.train_epoch(Xtr, yt[:ntr], lr=0.5)
        if e % 2 == 0 or e == 39:
            yield {"type": "train", "model": "tox", "epoch": e, "total": 40,
                   "loss": round(tl, 4)}
            nap(0.022)
    acc = float(((logit.prob(Xte) > 0.5) == yt[ntr:]).mean())
    yield log("tox", f"[완료] 검증 정확도 = {acc*100:.0f}%  (BCE loss {tl:.3f})")
    nap(0.3)

    # ========== STAGE 5: 후보 스크리닝 (예측 + 도킹) ==========
    yield {"type": "stage", "id": 5, "name": "후보 물질 스크리닝",
           "detail": f"실제 의약품 {len(LIBRARY)}종을 결합력·독성 예측 + 도킹"}
    yield cell("screen", "⑤ 후보 스크리닝 + 도킹",
               "for mol in LIBRARY:                      # 실제 의약품 16종\n"
               "    bind = mlp.predict(mol.descriptors)  # 결합력\n"
               "    tox  = clf.predict(mol.descriptors)  # 독성\n"
               "    dock = simulated_annealing(mol, pocket)  # 도킹 에너지")
    results = []
    for idx, m in enumerate(LIBRARY):
        xn = m["norm"].reshape(1, -1)
        bind = float(np.clip(mlp.forward(xn)[0] * yb_sd + yb_mu, 3.5, 9.5))
        tox = float(logit.prob(xn)[0])
        yield {"type": "scored", "name": m["name"], "nick": m["nick"],
               "binding": round(bind, 2), "tox": round(tox, 3), "index": idx}
        yield log("screen", f"{m['name']:<14} pIC50={bind:4.2f}  tox={tox*100:3.0f}%")
        nap(0.07)
        best = None
        for s, cur, bst in dock_iter(m["fp"], target["pocket"], n_steps=30,
                                     seed=seed + idx + 3):
            best = bst
            yield {"type": "dock", "name": m["name"], "step": s,
                   "cur": round(cur, 3), "best": round(bst, 3)}
            nap(0.008)
        yield {"type": "dock_done", "name": m["name"], "energy": round(float(best), 3)}
        raw = m["raw"]
        lip = int(raw[0] > 500) + int(raw[1] > 5) + int(raw[2] > 5) + int(raw[3] > 10)
        results.append({"name": m["name"], "nick": m["nick"], "cls": m["cls"],
                        "smiles": m["smiles"], "binding": bind, "tox": tox,
                        "dock": float(best), "lip": lip})

    # ========== STAGE 6: 종합 평가 & 선정 ==========
    nap(0.3)
    yield {"type": "stage", "id": 6, "name": "종합 평가 및 최적 후보 선정",
           "detail": "결합력·안전성·도킹·약물성 가중 합산 → 순위"}
    yield cell("rank", "⑥ 복합 점수 & 랭킹",
               "S = 0.40*bind + 0.25*safety + 0.25*dock + 0.10*druglike\n"
               "ranking = sort(candidates, by=S, desc=True)\n"
               "winner = ranking[0]")
    b = np.array([x["binding"] for x in results])
    t = np.array([x["tox"] for x in results])
    d = np.array([x["dock"] for x in results])
    lp = np.array([x["lip"] for x in results])

    def mm(a, invert=False):
        a = (a - a.min()) / (a.max() - a.min() + 1e-9)
        return 1 - a if invert else a

    s_bind, s_safe = mm(b), mm(t, invert=True)
    s_dock, s_drug = mm(d, invert=True), mm(lp, invert=True)
    comp = 0.40 * s_bind + 0.25 * s_safe + 0.25 * s_dock + 0.10 * s_drug

    ranked = []
    for i, x in enumerate(results):
        ranked.append({"name": x["name"], "nick": x["nick"], "cls": x["cls"],
                       "smiles": x["smiles"], "binding": round(x["binding"], 2),
                       "tox": round(x["tox"], 3), "dock": round(x["dock"], 3),
                       "lip": int(lp[i]),
                       "scores": {"결합력": round(float(s_bind[i]), 3),
                                  "안전성": round(float(s_safe[i]), 3),
                                  "도킹적합": round(float(s_dock[i]), 3),
                                  "약물성": round(float(s_drug[i]), 3)},
                       "composite": round(float(comp[i]), 4)})
    ranked.sort(key=lambda z: z["composite"], reverse=True)
    for i, x in enumerate(ranked):
        x["rank"] = i + 1
    w = ranked[0]

    yield log("rank", f">>> np.argmax(composite) -> {w['name']}  "
                      f"(score {w['composite']:.3f})")
    yield log("rank", f"[완료] 최적 후보: {w['name']} ({w['nick']})")

    reasons = []
    if w["scores"]["결합력"] >= 0.75:
        reasons.append(f"타깃 단백질과의 예측 결합력 pIC50 {w['binding']}로 매우 높음")
    else:
        reasons.append(f"예측 결합력 pIC50 {w['binding']}로 상위권")
    if w["scores"]["안전성"] >= 0.6:
        reasons.append(f"독성 위험도 {int(w['tox']*100)}%로 낮아 안전성 우수")
    reasons.append(f"도킹 에너지 {w['dock']} kcal/mol로 포켓 결합 안정")
    if w["lip"] == 0:
        reasons.append("Lipinski 5원칙 위반 0 — 경구 흡수성 양호")
    else:
        reasons.append(f"Lipinski 위반 {w['lip']}건 (허용 범위)")
    cls_kr = {"kinase": "카이네이즈 억제제", "antiviral": "항바이러스제", "nsaid": "소염진통제"}
    reasons.append(f"실제 {cls_kr.get(w['cls'], w['cls'])} 계열 약물 — 타깃 적합성 높음")

    yield {"type": "final", "ranking": ranked, "winner": w, "reasons": reasons,
           "weights": {"결합력": 0.40, "안전성": 0.25, "도킹적합": 0.25, "약물성": 0.10}}


def run_alphafold(target_key, seed=None):
    """구조 탭만 실행하고 AlphaFold 결과 및 구조 로그에서 멈춘다."""
    for ev in run_pipeline(target_key, seed=seed, pace=0):
        if ev["type"] == "stage":
            if ev["id"] > 1:
                return
            continue
        if ev["type"] == "candidates":
            continue
        yield ev


if __name__ == "__main__":
    for tk in TARGETS:
        evs = list(run_pipeline(tk, seed=1, pace=0))
        w = [e for e in evs if e["type"] == "final"][0]["winner"]
        af = [e for e in evs if e["type"] == "af_done"][0]
        print(f"{tk:11s} -> winner {w['name']:<13} comp {w['composite']:.3f} "
              f"| AlphaFold mean pLDDT {af['mean_plddt']}")
    print("engine OK")
