# -*- coding: utf-8 -*-
"""
engine.py — AI 신약 스크리닝 엔진 (진짜로 동작하는 경량 모델)

이 파일은 "화면 데모용 가짜"가 아니라 실제로:
  1) 타깃(질병)에 맞는 합성 구조-활성 데이터를 만들고
  2) 작은 신경망(MLP)을 런타임에 학습시켜 결합력(binding affinity)을 예측하고
  3) 로지스틱 회귀로 독성/ADMET 위험도를 예측하고
  4) 시뮬레이티드 어닐링으로 도킹(docking) 에너지를 샘플링하고
  5) 세 모델 결과를 합성 점수로 묶어 최적 후보를 선정한다.

모든 과정은 numpy 로만 구현되어 가볍고 빠르다(수백 샘플, 수백 epoch -> 1초 내외).
학생들에게 "진짜 모델이 돌고 중간 과정이 실시간으로 움직인다"를 보여주기 위한 엔진.
"""

import numpy as np
import time

rng_global = np.random.default_rng(7)

# ----------------------------------------------------------------------------
# 1. 분자 서술자(descriptor) 정의
#    실제 신약개발에서 쓰는 물리화학 성질들을 7개 feature 로 요약
# ----------------------------------------------------------------------------
FEATURE_NAMES = ["분자량(MW)", "지용성(logP)", "수소공여(HBD)",
                 "수소수용(HBA)", "극성표면적(TPSA)", "회전결합(RotB)", "방향족고리(Ar)"]

# feature 정규화를 위한 대략적 범위 (min, max)
FEATURE_RANGE = np.array([
    [150, 550],   # MW
    [-1.0, 5.5],  # logP
    [0, 5],       # HBD
    [1, 10],      # HBA
    [20, 140],    # TPSA
    [0, 10],      # RotB
    [0, 4],       # 방향족 고리 수
], dtype=float)


def _norm(x):
    """원시 서술자 벡터 -> 0~1 정규화"""
    lo = FEATURE_RANGE[:, 0]
    hi = FEATURE_RANGE[:, 1]
    return np.clip((x - lo) / (hi - lo + 1e-9), 0, 1)


# ----------------------------------------------------------------------------
# 2. 타깃(개발하려는 약 종류) 정의
#    각 타깃은 "이상적인 분자 프로필"과 결합 포켓 특성을 가진다.
#    -> 사용자가 어떤 약을 고르느냐에 따라 최적 후보가 실제로 달라진다.
# ----------------------------------------------------------------------------
TARGETS = {
    "oncology": {
        "label": "항암제",
        "protein": "EGFR 카이네이즈 (암세포 증식 신호 효소)",
        "desc": "암세포의 성장 신호를 차단하는 분자를 찾습니다.",
        # 이상 프로필(정규화 공간): 중간 분자량, 높은 지용성, 방향족 많음
        "ideal": np.array([0.55, 0.75, 0.25, 0.45, 0.35, 0.30, 0.80]),
        "pocket": np.array([0.8, 0.6, 0.2, 0.4, 0.3, 0.5]),  # 도킹 포켓 벡터(6bit)
        "emoji": "🧬",
    },
    "antiviral": {
        "label": "항바이러스제",
        "protein": "바이러스 프로테아제 (복제 효소)",
        "desc": "바이러스가 자신을 복제하는 데 쓰는 효소를 막는 분자를 찾습니다.",
        "ideal": np.array([0.65, 0.40, 0.55, 0.70, 0.70, 0.55, 0.40]),
        "pocket": np.array([0.3, 0.7, 0.6, 0.5, 0.8, 0.2]),
        "emoji": "🦠",
    },
    "antiinflam": {
        "label": "항염증제",
        "protein": "COX-2 효소 (염증 유발 물질 생성)",
        "desc": "통증과 부기를 일으키는 염증 효소를 선택적으로 억제하는 분자를 찾습니다.",
        "ideal": np.array([0.40, 0.55, 0.40, 0.50, 0.55, 0.35, 0.60]),
        "pocket": np.array([0.5, 0.4, 0.5, 0.7, 0.4, 0.6]),
        "emoji": "🔥",
    },
}


# ----------------------------------------------------------------------------
# 3. 후보 물질 라이브러리 (가상의 신약 후보 12종)
#    각 후보는 고유한 서술자 벡터 + 6bit 분자지문(fingerprint)을 가진다.
# ----------------------------------------------------------------------------
def _make_library():
    names = [
        ("CMP-01", "젤리티닙"), ("CMP-02", "아바록신"), ("CMP-03", "네오스타틴"),
        ("CMP-04", "카르비돈"), ("CMP-05", "루미페린"), ("CMP-06", "테가졸릴"),
        ("CMP-07", "퀴노바이드"), ("CMP-08", "엑시모랄"), ("CMP-09", "플록사메어"),
        ("CMP-10", "베르니클릴"), ("CMP-11", "소라테닙"), ("CMP-12", "다이메록신"),
    ]
    r = np.random.default_rng(42)
    lib = []
    for code, nick in names:
        raw = np.array([
            r.uniform(180, 520),   # MW
            r.uniform(-0.5, 5.2),  # logP
            r.integers(0, 5),      # HBD
            r.integers(1, 9),      # HBA
            r.uniform(25, 135),    # TPSA
            r.integers(0, 9),      # RotB
            r.integers(0, 4),      # 방향족 고리
        ], dtype=float)
        fp = r.random(6)  # 분자지문 (도킹에서 포켓과 상호작용)
        lib.append({
            "code": code, "nick": nick,
            "raw": raw, "norm": _norm(raw), "fp": fp,
        })
    return lib


LIBRARY = _make_library()


# ----------------------------------------------------------------------------
# 4. 합성 '정답' 함수 — 실제 실험 데이터를 흉내낸 ground truth
#    모델은 이 함수를 "모른 채" 데이터만 보고 학습한다.
# ----------------------------------------------------------------------------
def _true_binding(norm_feats, target):
    """타깃별 결합력(pIC50 유사값, 4~9 범위). 이상 프로필에 가까울수록 높음."""
    ideal = target["ideal"]
    dist = np.sqrt(np.sum((norm_feats - ideal) ** 2, axis=-1))  # 유클리드 거리
    # 거리가 가까울수록 결합 ↑, 약간의 비선형 + 지용성 보너스
    val = 9.0 - 2.6 * dist + 0.5 * np.sin(norm_feats[..., 1] * 3.0)
    return np.clip(val, 3.5, 9.5)


def _true_tox(norm_feats):
    """독성 확률(0~1). 과도한 지용성/분자량/회전결합이 위험을 높임 (경험칙)."""
    z = (2.4 * norm_feats[..., 1]      # 높은 logP -> 위험
         + 1.6 * norm_feats[..., 0]    # 큰 분자량 -> 위험
         + 1.2 * norm_feats[..., 5]    # 많은 회전결합 -> 흡수 불량
         - 2.2)
    return 1.0 / (1.0 + np.exp(-z))


# ----------------------------------------------------------------------------
# 5. 모델 A: 작은 신경망 (결합력 회귀) — 런타임 학습
# ----------------------------------------------------------------------------
class TinyMLP:
    """1-은닉층 MLP (numpy). 결합력(pIC50)을 회귀 예측."""

    def __init__(self, n_in=7, n_hid=16, seed=0):
        r = np.random.default_rng(seed)
        self.W1 = r.normal(0, 0.6, (n_in, n_hid))
        self.b1 = np.zeros(n_hid)
        self.W2 = r.normal(0, 0.6, (n_hid, 1))
        self.b2 = np.zeros(1)

    def forward(self, X):
        self.z1 = X @ self.W1 + self.b1
        self.a1 = np.tanh(self.z1)
        return (self.a1 @ self.W2 + self.b2).ravel()

    def train_epoch(self, X, y, lr=0.05):
        n = len(X)
        pred = self.forward(X)
        d = (pred - y).reshape(-1, 1) / n          # dL/dout
        gW2 = self.a1.T @ d
        gb2 = d.sum(0)
        da1 = d @ self.W2.T
        dz1 = da1 * (1 - self.a1 ** 2)
        gW1 = X.T @ dz1
        gb1 = dz1.sum(0)
        for p, g in [(self.W1, gW1), (self.b1, gb1), (self.W2, gW2), (self.b2, gb2)]:
            p -= lr * g
        return float(np.mean((pred - y) ** 2))      # MSE


# ----------------------------------------------------------------------------
# 6. 모델 B: 로지스틱 회귀 (독성/ADMET 분류) — 런타임 학습
# ----------------------------------------------------------------------------
class LogisticReg:
    def __init__(self, n_in=7, seed=1):
        r = np.random.default_rng(seed)
        self.w = r.normal(0, 0.3, n_in)
        self.b = 0.0

    def prob(self, X):
        return 1.0 / (1.0 + np.exp(-(X @ self.w + self.b)))

    def train_epoch(self, X, y, lr=0.3):
        p = self.prob(X)
        err = p - y
        self.w -= lr * (X.T @ err) / len(X)
        self.b -= lr * err.mean()
        eps = 1e-7
        return float(-np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)))


# ----------------------------------------------------------------------------
# 7. 모델 C: 도킹 시뮬레이션 (시뮬레이티드 어닐링)
#    후보의 분자지문이 타깃 포켓에 얼마나 잘 맞는지 '포즈'를 샘플링하며 탐색.
#    반복마다 best 에너지가 수렴 -> 실시간으로 움직이는 선으로 보여줄 수 있다.
# ----------------------------------------------------------------------------
def dock_iter(fp, pocket, n_steps=36, seed=0):
    """
    에너지(낮을수록 좋음)를 어닐링으로 최소화.
    yield (step, current_energy, best_energy) 로 매 스텝을 스트리밍.
    """
    r = np.random.default_rng(seed)
    pose = r.random(6)                       # 초기 포즈(회전/정렬 파라미터 추상화)
    def energy(p):
        # 포켓과 지문의 상보성 + 포즈 정렬 페널티
        comp = -np.sum(fp * pocket * (1 - np.abs(fp - p)))
        clash = 0.4 * np.sum((p - pocket) ** 2)
        return float(comp + clash)
    cur = energy(pose)
    best = cur
    T = 1.0
    for s in range(n_steps):
        cand = np.clip(pose + r.normal(0, 0.25, 6), 0, 1)
        e = energy(cand)
        if e < cur or r.random() < np.exp(-(e - cur) / max(T, 1e-3)):
            pose, cur = cand, e
        best = min(best, cur)
        T *= 0.92                            # 냉각
        yield s, cur, best
    return


# ----------------------------------------------------------------------------
# 8. 전체 파이프라인 — 제너레이터로 '이벤트'를 순차 방출(SSE 로 스트리밍됨)
# ----------------------------------------------------------------------------
def run_pipeline(target_key, seed=None, pace=1.0):
    """
    각 단계를 dict 이벤트로 yield. 서버는 이걸 그대로 SSE 로 흘려보낸다.
    pace: 실시간 애니메이션 속도 배율(0 이면 지연 없음). 교실 시연은 기본 1.0 (~4초).
    event 종류:
      stage        — 단계 전환 안내
      candidates   — 후보 라이브러리 공개
      train        — 학습 손실 1 epoch (실시간 선)
      scored       — 한 후보의 결합/독성 예측 완료
      dock         — 도킹 1 스텝 (실시간 선)
      dock_done    — 한 후보 도킹 종료
      final        — 최종 랭킹 + 선정 근거
    """
    def nap(sec):
        if pace > 0:
            time.sleep(sec * pace)

    if seed is None:
        seed = int(time.time()) % 100000
    r = np.random.default_rng(seed)
    target = TARGETS[target_key]

    # --- 후보 공개 ---
    yield {"type": "candidates", "target": {
        "key": target_key, "label": target["label"],
        "protein": target["protein"], "desc": target["desc"], "emoji": target["emoji"],
    }, "molecules": [
        {"code": m["code"], "nick": m["nick"],
         "features": {FEATURE_NAMES[i]: round(float(m["raw"][i]), 1) for i in range(7)}}
        for m in LIBRARY
    ]}

    # === STAGE 1: 합성 학습데이터 생성 ===
    nap(0.25)
    yield {"type": "stage", "id": 1, "name": "학습 데이터 생성",
           "detail": f"{target['protein']} 에 대한 가상 실험 데이터 400건 생성"}
    nap(0.35)
    N = 400
    Xtr = r.random((N, 7))
    y_bind = _true_binding(Xtr, target) + r.normal(0, 0.25, N)   # 노이즈 포함
    y_tox = (_true_tox(Xtr) > r.random(N)).astype(float)
    # 결합력 회귀용 정규화 라벨
    yb_mu, yb_sd = y_bind.mean(), y_bind.std() + 1e-9
    yb_norm = (y_bind - yb_mu) / yb_sd

    # === STAGE 2: 결합력 신경망 학습 (실시간 손실 곡선) ===
    nap(0.3)
    yield {"type": "stage", "id": 2, "name": "결합력 예측 신경망 학습",
           "detail": "작은 MLP(16 은닉뉴런)가 구조→활성 관계를 학습합니다"}
    nap(0.3)
    mlp = TinyMLP(seed=seed)
    EPOCHS = 60
    for e in range(EPOCHS):
        loss = mlp.train_epoch(Xtr, yb_norm, lr=0.15)
        if e % 2 == 0 or e == EPOCHS - 1:
            yield {"type": "train", "model": "binding", "epoch": e,
                   "total": EPOCHS, "loss": round(loss, 4)}
            nap(0.022)

    # === STAGE 3: 독성 로지스틱 회귀 학습 ===
    nap(0.3)
    yield {"type": "stage", "id": 3, "name": "독성/ADMET 분류기 학습",
           "detail": "로지스틱 회귀가 안전성 위험 신호를 학습합니다"}
    nap(0.3)
    logit = LogisticReg(seed=seed + 1)
    for e in range(40):
        loss = logit.train_epoch(Xtr, y_tox, lr=0.5)
        if e % 2 == 0 or e == 39:
            yield {"type": "train", "model": "tox", "epoch": e,
                   "total": 40, "loss": round(loss, 4)}
            nap(0.022)

    # === STAGE 4: 후보별 예측 + 도킹 (실시간 수렴 선) ===
    nap(0.3)
    yield {"type": "stage", "id": 4, "name": "후보 물질 스크리닝",
           "detail": "12개 후보 각각에 대해 결합력·독성 예측 + 도킹 시뮬레이션"}
    nap(0.3)

    results = []
    for idx, m in enumerate(LIBRARY):
        xn = m["norm"].reshape(1, -1)
        # 모델 A: 결합력 (역정규화 -> pIC50)
        bind = float(mlp.forward(xn)[0]) * yb_sd + yb_mu
        bind = float(np.clip(bind, 3.5, 9.5))
        # 모델 B: 독성 확률
        tox = float(logit.prob(xn)[0])
        yield {"type": "scored", "code": m["code"], "nick": m["nick"],
               "binding": round(bind, 2), "tox": round(tox, 3), "index": idx}
        nap(0.09)

        # 모델 C: 도킹 (스텝 스트리밍)
        best = None
        for s, cur, bst in dock_iter(m["fp"], target["pocket"],
                                     n_steps=30, seed=seed + idx + 3):
            best = bst
            yield {"type": "dock", "code": m["code"], "step": s,
                   "cur": round(cur, 3), "best": round(bst, 3)}
            nap(0.008)
        dock_energy = float(best)   # 낮을수록(음수일수록) 좋음
        yield {"type": "dock_done", "code": m["code"], "energy": round(dock_energy, 3)}

        # 약물성(Lipinski Rule of 5) 간단 점수
        raw = m["raw"]
        lip_viol = int(raw[0] > 500) + int(raw[1] > 5) + int(raw[2] > 5) + int(raw[3] > 10)
        results.append({
            "code": m["code"], "nick": m["nick"],
            "binding": bind, "tox": tox, "dock": dock_energy,
            "lipinski_violations": lip_viol, "raw": raw,
        })

    # === STAGE 5: 합성 점수 & 랭킹 ===
    nap(0.4)
    yield {"type": "stage", "id": 5, "name": "종합 평가 및 최적 후보 선정",
           "detail": "결합력 · 안전성 · 도킹 · 약물성을 가중 합산하여 순위를 매깁니다"}
    nap(0.6)

    b = np.array([x["binding"] for x in results])
    t = np.array([x["tox"] for x in results])
    d = np.array([x["dock"] for x in results])
    lp = np.array([x["lipinski_violations"] for x in results])

    def mm(a, invert=False):
        a = (a - a.min()) / (a.max() - a.min() + 1e-9)
        return 1 - a if invert else a

    s_bind = mm(b)                 # 높을수록 좋음
    s_safe = mm(t, invert=True)    # 독성 낮을수록 좋음
    s_dock = mm(d, invert=True)    # 에너지 낮을수록 좋음
    s_drug = mm(lp, invert=True)   # 위반 적을수록 좋음

    # 가중치: 결합 0.40, 안전 0.25, 도킹 0.25, 약물성 0.10
    composite = 0.40 * s_bind + 0.25 * s_safe + 0.25 * s_dock + 0.10 * s_drug

    ranked = []
    for i, x in enumerate(results):
        ranked.append({
            "code": x["code"], "nick": x["nick"],
            "binding": round(x["binding"], 2),
            "tox": round(x["tox"], 3),
            "dock": round(x["dock"], 3),
            "lipinski_violations": int(lp[i]),
            "scores": {
                "결합력": round(float(s_bind[i]), 3),
                "안전성": round(float(s_safe[i]), 3),
                "도킹적합": round(float(s_dock[i]), 3),
                "약물성": round(float(s_drug[i]), 3),
            },
            "composite": round(float(composite[i]), 4),
        })
    ranked.sort(key=lambda z: z["composite"], reverse=True)
    for i, x in enumerate(ranked):
        x["rank"] = i + 1

    winner = ranked[0]
    reasons = []
    if winner["scores"]["결합력"] >= 0.75:
        reasons.append(f"타깃 단백질과의 예측 결합력이 pIC50 {winner['binding']}로 매우 높음")
    else:
        reasons.append(f"예측 결합력 pIC50 {winner['binding']}로 상위권")
    if winner["scores"]["안전성"] >= 0.6:
        reasons.append(f"독성 위험도 {int(winner['tox']*100)}%로 낮아 안전성 우수")
    reasons.append(f"도킹 에너지 {winner['dock']} kcal/mol로 포켓 결합 안정")
    if winner["lipinski_violations"] == 0:
        reasons.append("Lipinski 5원칙 위반 0 — 경구 흡수성 양호")
    else:
        reasons.append(f"Lipinski 위반 {winner['lipinski_violations']}건 (허용 범위)")

    yield {"type": "final", "ranking": ranked, "winner": winner,
           "reasons": reasons,
           "weights": {"결합력": 0.40, "안전성": 0.25, "도킹적합": 0.25, "약물성": 0.10}}


if __name__ == "__main__":
    # CLI 자체 테스트 (지연 없음)
    for ev in run_pipeline("oncology", seed=1, pace=0):
        if ev["type"] in ("stage", "final", "candidates"):
            print(ev["type"], ev.get("name", ev.get("winner", "")))
    print("engine OK")
