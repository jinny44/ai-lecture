# 🧪 AI 신약 스크리닝 랩 (AI Drug Screening Lab)

머신러닝 · 딥러닝으로 **최적의 약물 후보를 찾는 과정**을 비전공자(학생)도 직관적으로
볼 수 있게 만든 교육용 인터랙티브 웹앱입니다.

**화면 데모용 가짜 UI가 아닙니다.** 사용자가 약 종류를 고르고 ▶시작을 누르면,
서버에서 **실제 numpy 모델들이 런타임에 학습·계산**하고 그 중간 과정이 실시간으로
브라우저에 스트리밍(Server-Sent Events)되어 선이 움직이고 후보가 하나씩 평가됩니다.

화면은 **3개 탭**으로 구성됩니다:
1. **🧪 스크리닝 파이프라인** — 단계별 진행 + 실시간 학습/도킹 곡선 + 후보 랭킹
2. **🧬 AlphaFold 구조예측** — 표적 단백질의 3D 구조를 recycling refinement 로 예측(회전하는
   3D 백본 + 잔기별 신뢰도 pLDDT 색상 + 결합 포켓). 실제 UniProt/AlphaFold-DB 등재번호 링크 포함.
3. **💻 실행 코드 콘솔** — 백엔드에서 실제로 돌아가는 코드와 **진짜 계산 결과 로그**를
   Jupyter 셀처럼 순차 표시. "실제 라이브러리가 돈다"를 직관적으로 증명.

---

## 핵심 구성 (진짜 엔진 + UI)

| 단계 | 내용 | 사용 모델 / 기법 |
|------|------|------------------|
| ① AlphaFold 구조예측 | 표적 단백질 3D 백본 + pLDDT 신뢰도 | **재귀 refinement** (8 recycle, numpy 좌표 생성) |
| ② 데이터 생성 | 타깃 결합 활성 가상 실험 데이터 400건 | 합성 데이터 (ground-truth + 노이즈), 학습/검증 분할 |
| ③ 결합력 예측 | 분자 구조 → 결합력(pIC50) 회귀 | **작은 신경망 MLP** (16 은닉뉴런, 런타임 학습) |
| ④ 독성 예측 | 안전성/ADMET 위험도 분류 | **로지스틱 회귀** (런타임 학습) |
| ⑤ 도킹 | 분자가 단백질 포켓에 맞는 자세 탐색 | **시뮬레이티드 어닐링** (포즈 샘플링, 수렴 실시간) |
| ⑥ 종합 선정 | 결합력·안전성·도킹·약물성 가중 합산 → 순위 | 다기준 복합 점수 (Lipinski 5원칙 포함) |

- **실제 승인 의약품 16종**을 후보 라이브러리로 사용 (실제 PubChem 물성치 + SMILES):
  - 카이네이즈 억제제: Imatinib, Gefitinib, Erlotinib, Sorafenib, Dasatinib
  - 항바이러스제: Nirmatrelvir, Ritonavir, Oseltamivir, Remdesivir, Acyclovir
  - 소염진통제(NSAID): Celecoxib, Ibuprofen, Naproxen, Diclofenac, Rofecoxib, Aspirin
- **고른 약 종류에 따라 실제로 최적 후보가 달라집니다.** 타깃별 이상 프로필을 해당 질환군
  실제 약물들의 평균 서술자로 잡는 유사도 기반 스크리닝이라, 항암제를 고르면 카이네이즈
  억제제가, 항바이러스제를 고르면 항바이러스약이 상위에 랭크됩니다.
- **실시간으로 움직이는 선 3개 + 회전 구조**: 결합력 신경망 손실 곡선, 독성 분류기 손실
  곡선, 도킹 에너지 수렴 곡선, 그리고 refinement 되며 신뢰도가 올라가는 3D 단백질 구조.

## 실행 방법

의존성은 `numpy` 하나뿐입니다 (Flask 등 불필요 — 순수 표준 라이브러리 HTTP 서버).

```bash
pip install -r requirements.txt   # numpy
python3 server.py                 # http://localhost:8000
```

브라우저에서 `http://localhost:8000` 접속 → 약 종류 선택 → **▶ 스크리닝 시작**.

포트를 바꾸려면: `PORT=9000 python3 server.py`

## 파일 구조

```
engine.py          # 엔진: 실제 의약품 라이브러리 + AlphaFold 구조생성 + MLP/로지스틱/도킹 + 파이프라인
server.py          # 순수 stdlib HTTP 서버 + SSE 실시간 스트리밍
static/
  index.html       # 3탭 UI 레이아웃 (스크리닝 / AlphaFold / 코드 콘솔)
  style.css        # 스타일
  app.js           # EventSource 소비 + 라이브 차트 + AlphaFold 3D 렌더 + 노트북 콘솔
requirements.txt   # numpy
```

## 엔진 단독 테스트

```bash
python3 engine.py   # 전체 파이프라인을 콘솔에서 즉시 실행(지연 없음)
```

## 교육용 참고 / 정직성 고지

- 후보 물질(Imatinib, Remdesivir, Celecoxib 등)과 서술자 값(MW/logP/TPSA 등), SMILES,
  표적 단백질의 UniProt/AlphaFold-DB 등재번호는 **실제 공개 데이터**입니다.
- 다만 결합력(pIC50)·독성·도킹 에너지·AlphaFold 구조는 **교육용 경량 시뮬레이션의 예측값**이며,
  실제 실험/임상 결과가 아닙니다. (AlphaFold 탭도 실제 AlphaFold 모델이 아니라 핵심 산출물을
  재현한 교육용 구현입니다.)
- 더 사실적으로 쓰려면: `engine.py` 의 `_REAL` 리스트를 ChEMBL/PubChem 실측 활성값으로 바꾸거나,
  AlphaFold 탭에서 AlphaFold-DB 공개 API/PDB 파일을 받아 실제 좌표로 렌더링하도록 확장할 수 있습니다.
