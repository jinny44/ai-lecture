# 🧪 AI 신약 스크리닝 랩 (AI Drug Screening Lab)

머신러닝 · 딥러닝으로 **최적의 약물 후보를 찾는 과정**을 비전공자(학생)도 직관적으로
볼 수 있게 만든 교육용 인터랙티브 웹앱입니다.

**화면 데모용 가짜 UI가 아닙니다.** 사용자가 약 종류를 고르고 ▶시작을 누르면,
서버에서 **실제 numpy 모델들이 런타임에 학습·계산**하고 그 중간 과정이 실시간으로
브라우저에 폴링 기반으로 순차 전달되어 선이 움직이고 후보가 하나씩 평가됩니다.

화면은 **3개 탭**으로 구성됩니다:
1. **🧪 스크리닝 파이프라인** — 단계별 진행 + 실시간 학습/도킹 곡선 + 후보 랭킹
2. **🧬 AlphaFold 구조예측** — 표적 단백질의 3D 구조를 **AlphaFold-DB에서 실제로 다운로드**해
   렌더링(회전하는 Cα 백본 + 잔기별 예측 신뢰도 pLDDT 색상 + 알려진 활성부위 포켓). 네트워크가
   막혀 있거나 모델이 없으면 자동으로 오프라인 합성 구조로 폴백하며 UI에 "오프라인 대체"로 표시됩니다.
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

브라우저에서 `http://localhost:8000` 접속 → **AI 신약 스크리닝** 또는 **AlphaFold 구조 보기**를 선택합니다. AlphaFold 구조 보기는 스크리닝 계산 없이 구조만 불러옵니다.

포트를 바꾸려면: `PORT=9000 python3 server.py`

### 무료 배포 (Render)

저장소 루트의 `render.yaml`을 Render Blueprint로 배포하면 도메인 없이 무료 `onrender.com` 주소를 받을 수 있습니다. Render 대시보드에서 저장소와 `ccr-9a9ebc42-qthcus` 브랜치를 선택해 Blueprint를 적용하세요.

무료 인스턴스는 15분 동안 요청이 없으면 잠들고, 다음 접속 때 다시 시작되는 데 약 1분이 걸릴 수 있습니다. 로컬 `pdb_cache/`도 영구 저장되지 않아 재시작 후에는 다시 다운로드합니다.

## 파일 구조

```
engine.py          # 엔진: 실제 의약품 라이브러리 + AlphaFold 구조생성 + MLP/로지스틱/도킹 + 파이프라인
server.py          # 순수 stdlib HTTP 서버 + 폴링 기반 실시간 진행 이벤트
static/
  index.html       # 작업 선택 화면과 3탭 UI (스크리닝 / AlphaFold / 코드 콘솔)
  style.css        # 스타일
  app.js           # 진행 이벤트 폴링 + 라이브 차트 + AlphaFold 3D 렌더 + 노트북 콘솔
requirements.txt   # numpy
```

## 엔진 단독 테스트

```bash
python3 engine.py   # 전체 파이프라인을 콘솔에서 즉시 실행(지연 없음)
```

## 교육용 참고 / 정직성 고지

- 후보 물질(Imatinib, Remdesivir, Celecoxib 등)과 서술자 값(MW/logP/TPSA 등), SMILES,
  표적 단백질의 UniProt/AlphaFold-DB 등재번호는 **실제 공개 데이터**입니다.
- **AlphaFold 탭의 단백질 구조·좌표·pLDDT 는 AlphaFold 예측값**입니다 — 서버가
  prediction API 에서 최신 `pdbUrl` 을 받아 PDB의 Cα 좌표와 B-factor(pLDDT)를 파싱합니다.
  받은 파일은 `pdb_cache/` 에 캐시됩니다. (실제 AlphaFold 모델을 직접 돌리는 것은 아니고, 이미
  계산되어 공개된 예측 구조를 받아오는 방식입니다.)
- 다만 결합력(pIC50)·독성·도킹 에너지는 **교육용 경량 시뮬레이션의 예측값**이며, 실제
  실험/임상 결과가 아닙니다.
- 더 사실적으로 쓰려면: `engine.py` 의 `_REAL` 리스트를 ChEMBL/PubChem 실측 활성값으로 바꾸거나,
  도킹을 AutoDock Vina 등 실제 도킹 엔진으로 교체할 수 있습니다.

### AlphaFold-DB 예측 구조 동작 조건
- `engine.py` 가 `https://alphafold.ebi.ac.uk` 로 HTTPS 접속하고 해당 UniProt 모델이 등록돼야 DB 구조가 뜹니다.
  (워크스테이션/로컬 PC 는 보통 바로 됩니다. 네트워크가 제한된 샌드박스에서는 막혀서 자동 폴백.)
- 타깃별 UniProt 번호: EGFR `P00533`, 인플루엔자 뉴라미니다제 `P03472`, COX-2 `P35354`.
- 현재 확인 기준 AlphaFold-DB API 는 EGFR·COX-2 모델을 제공하지만 P03472 는 API와 v4/v6 파일 URL 모두
  404 를 반환합니다. 해당 타깃은 정직하게 오프라인 대체 구조로 표시되며 잘못된 AlphaFold 항목 링크를 만들지 않습니다.
- 다른 단백질로 바꾸려면 `TARGETS` 의 `uniprot` 과 `active_site`(활성부위 잔기번호)만 바꾸면 됩니다.
