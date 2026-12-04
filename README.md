# 보험 약관 근거 검색 RAG

보험 상품 약관 PDF 하나를 대상으로, 질문마다 약관 원문 근거 5개를 순서대로 찾아 내는 검색기입니다. AI 심화과정 "RAG와 검색 평가" 실습 1~7과 약관 근거 검색 대회 제출 코드를 담았습니다.

- 발표자료: [docs/presentation/류준_보험약관RAG_1204.pdf](docs/presentation/류준_보험약관RAG_1204.pdf)
- 실험 기록 전체: [contest/RUNS.md](contest/RUNS.md), 원본 수치 [contest/runs.csv](contest/runs.csv)

## 결과

최종 제출 구성은 미세조정 없는 run32입니다. 채점 방식은 대회와 같게 재현했습니다(NFKC → 공백·문장부호 제거 → 글자 2-gram 70% 이상이면 정답, 주 지표 MRR@5).

| 평가 세트 | 문항 | MRR@5 | Hit@1 | Hit@5 | 비고 |
|---|---|---|---|---|---|
| 공식 Baseline (대회 README 값) | 250 | 0.532 | 0.440 | 0.680 | 대회 문항 |
| 자체 tune | 70 | 0.906 | 0.857 | 0.971 | 구성 선택에 사용, 낙관적 |
| 합성 검증 | 391 | 0.956 | 0.923 | 0.997 | 구성 선택에 사용, LLM이 만든 질문 |
| 자체 holdout (확정 후 1회) | 30 | 0.797 | 0.733 | 0.900 | 가장 편향이 적은 값, 30문항이라 오차가 큼 |

- 단계별로 보면 Baseline 0.527 → 조항 청킹 0.617 → bge-m3 0.709 → 리랭커 0.849 → 최종 0.906입니다(자체 tune). 가장 큰 개선은 임베딩·리랭커 교체였습니다.
- 질문당 약 0.7초(맥북 M5, MPS)이며, 같은 환경에서 제출 파일을 두 번 만들면 SHA256이 같습니다.
- 리더보드 점수는 이 저장소에 기록하지 않았습니다.

## 최종 검색 구성 (run32)

```
약관 PDF ─ PyMuPDF 파싱(머리글·바닥글 제거)
        └ 조항 경계를 지키며 200자 이하 조각으로 청킹
질문 ─ bge-m3(dense) + BM25(kiwi) → RRF로 후보 50개
     └ bge-reranker-v2-m3(fp16)로 다시 매김
     └ 맞은 조각 앞뒤 원문을 500자까지 채워 passage로 제출
     └ 앞 passage에 이미 든 조각은 뒤로
```

작게 찾고 넓게 제출합니다. 200자 조각은 리랭커가 맞는 문장을 정확히 고르게 하고, 500자 창은 채점 기준(근거의 70% 이상 포함)을 맞추기 위해 근거가 잘리지 않게 합니다. 대회 검색 경로는 로컬 모델만 쓰며 외부 API를 부르지 않습니다.

## 재학습 시도와 한계

약관 원문에서 Claude로 고객 말투 질문 1,706개를 만들어(비용 약 $2.35) 리랭커·임베딩 미세조정을 시도했습니다.

- 미세조정 리랭커는 tune을 0.974까지 올렸지만, 학습 근거와 평가 정답이 같은 조항이었습니다. 학습 근거가 겹친 33문항에서 +0.096, 처음 보는 조항의 검증 질문에서 +0.011 [+0.002, +0.020]이었습니다.
- 대회는 같은 약관에 대한 새 질문이므로 전 조항 학습 자체는 문제가 아니라고 판단해, 질문 단위로 유출을 막고 전 조항으로 다시 학습하는 방식으로 바꿨습니다.
- 고사양 GPU 없이 맥북 MPS로는 리랭커 학습이 epoch당 약 19분이고, 임베딩 학습과 후보 비교까지 수 시간이 더 필요해 중단했습니다. 그래서 검증을 마친 기본 모델(run32)로 제출했습니다. GPU가 있으면 이 과정을 반복해 정확도를 더 올릴 수 있습니다.

## 폴더

| 경로 | 내용 |
|---|---|
| `policyrag/` | 대회 검색기: 파싱(`parse.py`), 조항 청킹(`chunk.py`), 색인·모델(`index.py`), 검색(`retriever.py`), 채점 재현(`scoring.py`) |
| `contest/` | 대회 실험: Baseline 재현, 자체 평가셋(`devset.json`), 실험(`experiment.py`, `synth_eval.py`), 합성 질문(`synth.py`, `synth_hard.py`, `synth/`), 미세조정(`train.py`), 제출(`make_submission.py`, `validate.py`) |
| `labs/` | 실습 0~7: 파서 비교, 청킹 비교, 벡터 검색 데모, 하이브리드, 리랭크, 근거 답변기, 자체 평가. 각 실습이 만든 HTML 보고서도 함께 있음 |
| `llm/` | Claude API 래퍼: 구조화 출력, 도구 루프, 비용 장부·상한, 한국어 오류 |
| `tests/` | pytest (대회 검색기·채점·합성·학습·실습·LLM 래퍼) |
| `docs/` | 설계·계획 문서, 발표자료 |

## 실행

필요: macOS 또는 Linux, Python 3.11, [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env          # 실습 0·6·7과 합성 질문 생성에만 ANTHROPIC_API_KEY 필요
.venv/bin/python -m pytest -q
```

약관 PDF와 대회 자료는 대회 규칙상 저장소에 넣지 않았습니다. 대회 사이트에서 받아 다음 위치에 둡니다.

```
data/policy.pdf                  # 약관 PDF
data/submission_template.json    # 대회 질문 템플릿
```

모델은 실행 중에 내려받지 않으므로 미리 받아 둡니다.

```bash
hf download BAAI/bge-m3
hf download BAAI/bge-reranker-v2-m3
```

제출 파일 만들기:

```bash
.venv/bin/python contest/make_submission.py      # contest/out/final/submission.json
.venv/bin/python contest/validate.py contest/out/final/submission.json
```

실습은 `labs/` 각 파일 첫 줄의 사용법을 따릅니다(예: `labs/build_db.py` → `labs/server.py`).

## 지킨 원칙

- 대회 질문 템플릿은 제출 스크립트만 프로그램으로 읽고, 열어 보거나 튜닝에 쓰지 않았습니다. 질문별 규칙·하드코딩은 없습니다.
- 자체 평가셋은 tune 70 / holdout 30으로 나누고, holdout은 구성을 커밋한 뒤 한 번만 쟀습니다.
- 채택은 부트스트랩(1만 회, seed 42) 95% 구간으로 판단했고, 점수가 내려간 실험도 모두 기록했습니다. 비교를 40여 번 해서 tune·검증 점수는 낙관적입니다.
- Claude에는 공개 약관 원문과 직접 만든 질문만 보냈습니다.

## 미완성

- 상담사용 멀티턴 챗봇(설계 문서의 Task 6·7)은 구현하지 않았습니다.
