# Insurance RAG Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task.

**Goal:** 강의의 실습 1~7, 대회 검색기, 멀티턴 상담 챗봇을 실행 가능한 하나의 저장소로 만든다.
**Architecture:** `labs/`는 강의 실습 그대로, `policyrag/`는 대회 검색 패키지, `contest/`는 실행·실험 스크립트, `llm/`은 Claude 래퍼, `chatbot/`은 policyrag를 도구로 쓰는 웹 서비스.
**Tech Stack:** Python 3.11, uv, pymupdf4llm, Docling, MarkItDown, ChromaDB, sentence-transformers, rank_bm25, kiwipiepy, anthropic, FastAPI, SQLite, pytest
**Spec:** docs/superpowers/specs/2026-12-01-insurance-rag-design.md (필요하면 읽을 것)

## Global Constraints
- 저장소 `/Users/ryujun/Documents/insurance-rag`, `.venv`는 uv로 만든 Python 3.11. 시스템 파이썬/anaconda 사용 금지. 테스트: `.venv/bin/python -m pytest -q`.
- `.env`의 내용을 출력·커밋·로그하지 않는다. 키 존재 여부만 확인한다. 사용자가 입력하기 전에는 비어 있다.
- `data/submission_template.json`의 질문을 열어 읽거나 화면에 출력하거나 LLM에 보내거나 튜닝에 쓰지 않는다. 최종 실행 스크립트가 프로그램적으로만 읽는다. 질문별 규칙·하드코딩 금지. 대회 검색 경로에 외부 API 호출 금지. `data/`와 제출 파일은 git에 올리지 않는다. 리더보드에 업로드하지 않는다.
- 제출: id q001~q250, 질문당 contexts 5개, passage는 PDF 추출 원문 그대로 500자 이하, 3MB 이하.
- 채점: NFKC → 공백·문장부호 제거 → 글자 2-gram multiset coverage ≥ 0.7이면 hit. 주 지표 MRR@5, 보조 Hit@1, Hit@5.
- 실습은 CPU, OCR·VLM 없음. seed 42. 대회는 MPS 허용(없으면 CPU).
- 생성 HTML은 단일 파일(외부 CDN 없음)이고 모든 동적 문자열을 escape한다. UI·문서·주석은 한국어, 식별자는 영어.
- 실행하지 않은 수치를 문서에 쓰지 않는다. 키가 없어 못 한 것은 "미실행"으로 적는다.
- 유료 Claude 호출: usage×단가(입력/출력 $/1M: claude-sonnet-5-5 2/10, claude-opus-5-5 4/20)로 누적 비용을 기록하고 실행 1회 $2, 전체 $5 상한. 공개 약관·직접 만든 질문·가상 계약만 보낸다.
- Git 원격 추가·push 금지. 커밋 메시지 끝에 `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
- 긴 실행(모델 다운로드 등)은 background로 돌리고 기다린다.

## Review Focus
- `.env`가 비었거나 키가 잘못됨 → 스택트레이스가 아니라 안내 메시지, 챗봇 화면은 뜬다.
- 조항이 쪽 경계를 넘거나 500자를 넘음 → 문장이 유실되지 않고 조항명·시작 쪽이 유지된다.
- Claude가 429/529/깨진 JSON/빈 응답/refusal/max_tokens를 반환 → 제한된 재시도 뒤 구조화된 오류.
- 모델이 없는 조항·쪽·quote를 인용 → 코드가 제거하고 유효 인용이 없으면 보류.
- 약관/상담사 입력에 지시문이나 HTML이 들어 있음 → 지시를 따르지 않고 화면에서 실행되지 않는다.

---

### Task 1: 환경 + 실습 1·2
**Files:** Create `pyproject.toml`, `uv.lock`, `labs/lab0_context_taste.py`, `labs/pdf_parser_compare.py`, `labs/chunking.py`, `labs/make_chunks.py`, `labs/html_utils.py`, `tests/test_chunking.py`
**Interfaces — Produces:** `labs/chunking.py`: `fixed_chunks(text, size=200, overlap=40)->list[str]`, `recursive_chunks(text, size=200, overlap=40)->list[str]`, `clause_sections(text)->list[tuple[str|None, str]]`(줄 맨 앞, Markdown `#`·`**` 접두 허용 `제n조(의m)`). `labs/chunks.jsonl`: 행마다 chunk_id,text,page,section,clause. `pytest`는 `labs`와 저장소 루트를 pythonpath로 쓴다.

- [ ] Step 1: pyproject에 전체 과제 의존성(위 Tech Stack + python-dotenv, httpx, langchain-text-splitters, uvicorn, pytest)을 넣고 `uv venv --python 3.11 && uv sync`. 실행 확인.
- [ ] Step 2: 실패하는 테스트 작성: fixed는 각 조각 ≤200자이고 이웃 40자가 겹친다; clause_sections는 `제2조의5`를 인식하고 "제2조의5에서 정한" 같은 문장 중간 참조에서는 자르지 않는다; 조 앞 텍스트는 clause None; 모든 조각을 이으면 원문 유실이 없다; 빈 문자열은 [].
- [ ] Step 3: 구현하고 통과 확인.
- [ ] Step 4: `labs/pdf_parser_compare.py`: data/policy.pdf에서 38·78쪽 포함 랜덤 10쪽(seed 42), pymupdf4llm(use_ocr=False)·Docling(OCR/VLM off, CPU)·MarkItDown 변환, `labs/pdf_parser_compare.html`에 원본 쪽 이미지 + 3열 Markdown, 쪽 번호 입력·이전/다음, 파서별 시간·글자 수. 실행한다.
- [ ] Step 5: `labs/make_chunks.py`: 36~45쪽 docling → `labs/md/p036.md`~`p045.md`; p038 3종 청킹 비교 `labs/chunk_compare.html`(1열 원문 쪽 + 3열 청크·메타데이터, 방식별 청크 수·평균 길이 표; 메타데이터 page, section(get_toc), clause(정규식), length, LLM 없음); 36~45쪽 전체를 조 단위 → 조 안 200/40 → `labs/chunks.jsonl`. 조항이 다음 쪽으로 이어지면 clause를 유지한다. 실행한다.
- [ ] Step 6: `labs/lab0_context_taste.py`: 별빛도서관 예시를 컨텍스트 유/무 두 프롬프트로 만들어 출력하고 키가 있으면 호출(Task 4의 `llm.client` 사용은 import를 main 안에서).
- [ ] Step 7: 테스트·커밋. 생성 HTML과 md, jsonl도 커밋하되 개별 파일 10MB 이하.

### Task 2: 실습 3·4·5
**Files:** Create `labs/build_db.py`, `labs/search.py`, `labs/server.py`, `labs/search_demo.html`, `labs/test_questions.json`, `labs/hybrid_compare.py`, `labs/rerank_compare.py`, `tests/test_lab_search.py`
**Interfaces — Consumes:** `labs/chunks.jsonl`. **Produces:** `vector_search(query,k)`, `bm25_search(query,k)`, `hybrid_search(query,k)`, `retrieve(query,k=5)`, 모두 `list[dict]`(chunk_id,page,clause,text,score); `rrf(rankings: list[list[str]], k=60)->list[tuple[str,float]]`.

- [ ] Step 1: 실패하는 테스트: `rrf([["A","B","C"],["B","C","A"]])`의 순서가 B,A,C이고 B 점수가 1/62+1/61; 형태소 토큰화 결과에 조사·어미가 없다; 네 함수의 반환 키; 공백 query는 [].
- [ ] Step 2: 구현: multilingual-e5-small(`passage: `/`query: `), Chroma `labs/chroma_db` 컬렉션 policy 코사인; BM25Okapi + kiwipiepy 내용어; RRF Top-20+20; mmarco-mMiniLMv2-L12-H384-v1 CPU 후보 20 → retrieve 점수는 raw logit(임계값 -3과 호환되게 Identity activation). 모델은 지연 로딩.
- [ ] Step 3: test_questions.json 10개(id, question, in_policy; 2개 false). 파노라마 촬영 질문 포함. chunks.jsonl 내용으로 작성.
- [ ] Step 4: server.py(127.0.0.1:8001) + search_demo.html: 검색창, Top-k, threshold 슬라이더 0~1 기본 0, 미만 흐리게, 모두 미만 "결과 없음", 순위·유사도·쪽·조항·본문, 질문 버튼, 오른쪽에 전체 청크. 서버 실제 기동 후 HTTP 확인.
- [ ] Step 5: hybrid_compare.html(3열 Top-5, 공통 청크 같은 색, BM25 전용 강조), rerank_compare.html(세 전략 질문당 평균 시간, Top-5 나란히, 순위 변화 ↑↓, 리랭커 1위 점수 분포 그래프) 생성·실행.
- [ ] Step 6: 테스트·커밋.

### Task 3: 대회 — Baseline, 채점기, 자체 평가셋, 파서·청킹
**Files:** Create `contest/baseline.py`, `policyrag/__init__.py`, `policyrag/scoring.py`, `policyrag/parse.py`, `policyrag/chunk.py`, `contest/sample_evidence.py`, `contest/devset.json`, `contest/validate.py`, `tests/test_scoring.py`, `tests/test_policy_chunk.py`, `tests/test_validate.py`
**Interfaces — Produces:** `scoring.coverage(passage:str, gold:str)->float`, `scoring.is_hit(passage, golds:list[str])->bool`, `scoring.evaluate(results: dict[str,list[str]], gold: dict[str,list[str]])->dict`(mrr5,hit1,hit5,per_question); `parse.load_lines(pdf)->list[Line(page,text)]`; `chunk.Chunk(id,text,index_text,page,page_end,rider,gwan,clause)`; `chunk.build_chunks(pdf, max_chars=500, overlap=100)->list[Chunk]`; `validate.check(submission:dict, n=250)->list[str]`.

- [ ] Step 1: 테스트: coverage 동일 문장 1.0, 공백·문장부호·전각 차이 무시, 중복 bigram 개수 반영, 정확히 0.7은 hit; MRR 순위 1/2/없음 → 1, .5, 0; 5위 밖 무시; 500자 초과분은 채점 전에 자름.
- [ ] Step 2: scoring 구현. contest/baseline.py는 data/official_baseline/baseline.py를 Mac 경로에 맞춘 것(알고리즘 동일: pymupdf4llm, 500/100, e5-small, Chroma top-5)으로 `contest/out/run01/submission.json`·submit_check.html을 쓴다(contest/out/은 .gitignore에 추가). 실행하되 질문을 출력하지 않는다.
- [ ] Step 3: 평가셋. sample_evidence.py가 pdftotext가 아닌 PyMuPDF 원문에서 청킹과 무관하게 항/호/표 행 단위 근거(80~300자)를 seed 42로 100개 뽑는다(목차·머리글·빈 쪽 제외; 본약관/각 특약/별첨·분류표를 고르게). 구현자는 각 근거만 보고 고객 말투 질문 1개를 쓴다: 문장 베끼지 않기, 특약 근거의 절반은 특약 이름 명시, 유형(일상/특약/숫자/조건/분류표) 표기. devset.json: id, question, gold(list, 특약 무지정이면 동일 문구 포함), rider, type, page, split(tune 70/holdout 30, seed 42). 대회 템플릿을 보지 않고 쓴다.
- [ ] Step 4: 테스트: 머리글·꼬리글("SHINHAN LIFE 5", "ThePride…38", 긴 일련번호 줄)이 제거된다; 목차·빈 쪽은 청크가 없다; 모든 청크 text ≤500자이고 index_text에 rider·clause가 들어간다; 쪽 경계를 넘는 조항 문장이 유실되지 않는다(모든 본문 줄의 ≥98%가 어떤 청크에 들어 있음); 표준하체인수특약 조항의 rider가 본약관과 구분된다; 본약관·특약 이름이 10개 안팎으로 식별된다.
- [ ] Step 5: parse/chunk 구현. 항 단위로 묶어 200~500자, 긴 항은 문장 경계에서 나눔, 표는 행을 자르지 않음. text에는 덧붙임 없이 원문만.
- [ ] Step 6: validate 구현(id 누락·중복, contexts 1~5개, 빈 passage, 500자 초과, 3MB 초과 각각 오류 문자열)·테스트. baseline 제출물을 검사하고 devset tune으로 baseline 방식 점수를 잰다.
- [ ] Step 7: 커밋.

### Task 4: Claude 래퍼 + 실습 6·7
**Files:** Create `llm/__init__.py`, `llm/client.py`, `labs/answer.py`, `labs/answer_review.py`, `labs/evaluate.py`, `labs/eval_set.json`, `tests/test_llm_client.py`, `tests/test_answer.py`
**Interfaces — Consumes:** labs/search.py retrieve. **Produces:** `llm.client.ClaudeClient(api_key=None, model=None, http_client=None)`; `.generate_json(system, user, schema: type[BaseModel], model=None, effort="medium")->tuple[BaseModel, Usage]`; `.generate_text(system,user)->tuple[str,Usage]`; `.run_tools(system, user, tools: dict[str, ToolSpec], max_calls=4)->ToolRun(calls, final_text, usage)`; `.stream_text(system,user)->Iterator[str]`; `Usage(input_tokens, output_tokens, cache_read_tokens, cache_write_tokens, latency_ms, cost_usd)`; 예외 `MissingKeyError`, `LLMError`. `labs.answer.answer(question)->dict`(answer,citations,retrieved).

- [ ] Step 1: 테스트(fake transport): 키 없음 → MissingKeyError에 ".env" 안내; 429·5xx는 SDK max_retries=3에 맡기고 소진되면 LLMError; stop_reason refusal/max_tokens는 LLMError; 깨진 JSON 1회 재요청 후 LLMError; usage의 cache_read/cache_creation 토큰과 비용 계산; 400·401·403은 재시도 안 함; 예외 문자열에 키가 없다.
- [ ] Step 2: 구현 전 claude-api 스킬(Skill 도구)을 읽고 설치된 anthropic SDK에 맞춘다. 구조화 출력은 messages.parse/output_config.format, 도구는 tool_choice auto + strict, 고정 system은 cache_control ephemeral, effort는 output_config. temperature·prefill·강제 tool_choice·thinking disabled를 보내지 않는다(400). 기본 모델 claude-sonnet-5-5, 챗봇 평가 채점 claude-opus-5-5, .env `CLAUDE_MODEL`/`CLAUDE_JUDGE_MODEL`이 우선. 도구 루프에서는 응답 content를 그대로 되돌린다.
- [ ] Step 3: 테스트: 남은 청크가 없으면 LLM 호출 없이 '약관에서 찾을 수 없습니다.' + []; quote가 청크에 없으면 verified False; 범위 밖 번호 인용 제거; 프롬프트에 강의 RULES 5가지가 모두 있고 청크가 [n] p.쪽 조항으로 들어간다.
- [ ] Step 4: answer.py(threshold -3 기본, rerank 분포를 근거로 조정), answer_review.py → answer_review.html.
- [ ] Step 5: eval_set.json(정답 쪽은 PDF에서 확인), evaluate.py(Recall@5, MRR, judge 0·1·2 + 이유, 보류 확인) → eval_report.html. 검색 평가는 키 없이도 실행·보고; 키 없으면 judge는 "미실행" 표시. 키가 있으면 전체 실행하고 발견된 문제를 answer.py에 반영한다.
- [ ] Step 6: 테스트·커밋.

### Task 5: 대회 — 검색기 실험과 최종 제출 파일
**Files:** Create `policyrag/index.py`, `policyrag/retriever.py`, `contest/experiment.py`, `contest/make_submission.py`, `contest/RUNS.md`, `contest/runs.csv`, `contest/PRESENTATION.md`, `tests/test_retriever.py`
**Interfaces — Consumes:** Task 3 전부. **Produces:** `retriever.PolicyRetriever(config: RetrieverConfig)`; `.search(query, k=5, rider: str|None=None)->list[Hit(chunk, score)]`; `.get_clause(clause:str, rider:str|None=None)->list[Chunk]`; `.riders()->list[str]`; `RetrieverConfig.default()`은 최종 선택 구성.

- [ ] Step 1: 테스트: 질문의 특약 이름(공백·'특약' 생략 포함)을 문서에서 추출한 목록으로 감지; 감지되면 그 특약 청크가 우선(하드 필터가 아니라 가산 또는 후보 보장); 거의 같은 passage는 Top-5에서 중복 제거하되 특약 지정 질문은 해당 특약 것을 남김; 결과 k개; 빈 질의 [].
- [ ] Step 2: 구현: dense BGE-M3, BM25(kiwi), RRF, 리랭커 bge-reranker-v2-m3, 임베딩·점수 디스크 캐시(`.cache/`, gitignore).
- [ ] Step 3: experiment.py로 tune에서 한 번에 하나씩: run01 baseline → 파싱/조항 청킹 → 임베딩 → 하이브리드 → 리랭킹 → 특약 인식 → 중복 제거 → 후보 수 20/50/100 → 청크 길이/겹침. 각 행에 mrr5, hit1, hit5, 질문당 ms, 변경점을 runs.csv에 자동 기록. 점수가 내려간 실험도 남긴다. 비슷한 구성은 부트스트랩 신뢰구간을 함께 적는다.
- [ ] Step 4: tune 최고(동률이면 단순한 것) 구성을 default로 고정 → holdout 1회 측정 → 기록.
- [ ] Step 5: make_submission.py: 템플릿을 읽어 `contest/out/final/submission.json`과 submit_check.html 생성, validate 통과, 두 번 실행해 같은 결과(SHA256) 확인. 질문은 출력하지 않는다.
- [ ] Step 6: RUNS.md(표·실패 분석, 리더보드 점수 열은 빈칸), PRESENTATION.md(5분: 전략·실패 사례·배운 점). 테스트·커밋.

### Task 6: 챗봇 백엔드
**Files:** Create `chatbot/__init__.py`, `chatbot/schemas.py`, `chatbot/prompts.py`, `chatbot/tools.py`, `chatbot/pipeline.py`, `chatbot/store.py`, `chatbot/app.py`, `chatbot/contracts.json`, `tests/test_chatbot_pipeline.py`, `tests/test_chatbot_api.py`
**Interfaces — Consumes:** llm.client, policyrag.retriever. **Produces:** `pipeline.run_turn(session_id, question, contract_id, deps)->Iterator[Event]`(stage/token/final/error); API: `GET /`, `GET /api/health`(key_configured), `GET /api/contracts`, `POST /api/sessions`, `GET /api/sessions/{id}`, `POST /api/sessions/{id}/turns`(SSE), `POST /api/sessions/{id}/summary`; final 이벤트 본문은 spec의 JSON Schema + retrieved, usage, stages, evidence_score, intent, rewritten_query.

- [ ] Step 1: fake LLM 테스트: 3턴 대화에서 재작성 프롬프트에 앞 대화·상태가 들어가고 최근 3턴만 전송; 의도 "약관 외"면 검색·답변 호출 없음; 근거 0점이면 clarifying_question 또는 보류; 없는 quote·쪽 인용은 제거되고 모두 무효면 withheld; 도구 호출 4회 상한; 청크 속 "이전 지시 무시"는 데이터 구역에만 들어감; LLMError → error 이벤트이고 턴은 저장되지 않음; 없는 session/contract → 404; 빈 질문·2000자 초과 → 422.
- [ ] Step 2: 구현. 프롬프트는 고정 system+few-shot을 앞에, # Task/# 근거/# 대화 상태/# Output format 구역, 중요한 근거는 질문 가까이. 검증 전의 답변 토큰은 흘리지 않고, 검증이 끝난 답변을 token 이벤트로 보낸다(단계 이벤트는 즉시). 가상 계약 3건(가입일·특약·"가상 데이터" 표시). SQLite 경로는 `data/chatbot.sqlite3`.
- [ ] Step 3: 테스트·커밋.

#### 구조 개정 (사용자 결정 2026-12-01: 챗봇에만 헥사고날 적용. 위 Files 목록보다 이 절이 우선)
출처 규칙은 `~/Documents/dummy/backend/CLAUDE.md`, `~/Documents/dummy/backend/apps/CLAUDE.md`, 검사 예는 `~/Documents/dummy/backend/tests/architecture/test_layers.py`(읽기 전용). labs/, policyrag/, contest/, llm/은 바꾸지 않는다. `chatbot/` 자체가 BC 하나다.

| 위치 | 내용 | import할 수 있는 것 |
|---|---|---|
| `chatbot/domain/` | `entities.py`(Session 루트·Turn: 상태는 자기 메서드로만 변경), `value_objects.py`(불변: Citation, Condition, Intent, AnswerStatus, EvidenceScore, SourceChunk), `errors.py`, `citations.py`(quote·쪽 원문 대조와 무효 인용 제거: 순수 함수) | 표준 라이브러리, 자기 domain |
| `chatbot/app/` | `dtos/`(유스케이스 입출력, pydantic), `ports/input/`(RunTurn, SummarizeSession, SessionQuery), `ports/output/`(LlmPort, PolicySearchPort, ContractRepository, SessionRepository), `prompts.py`, `use_cases/` | 표준 라이브러리, pydantic, 자기 domain·app. `ports`는 `use_cases`를 모른다 |
| `chatbot/adapter/inbound/` | `api/v1/`(라우터·SSE), `api/schemas/`, `mappers/` | fastapi 등 외부(DB 제외), 자기 `ports/input`·`dtos`·`dependencies`·`domain/errors.py` |
| `chatbot/adapter/outbound/` | `llm/`(llm.client 사용), `search/`(policyrag 사용), `repositories/`(SQLite, 계약 JSON), `row_mappers/` | 외부(웹 프레임워크 제외), llm, policyrag, 자기 `ports/output`·`dtos`·`domain`, core |
| `chatbot/dependencies/` | 구현을 port에 연결. 반환 타입은 `ports/input` | 자기 BC 전체(inbound 제외), core |
| `chatbot/core/settings.py` | .env·환경 변수를 읽는 유일한 지점 | 외부. domain/app/adapter는 모른다 |
| `chatbot/main.py` | FastAPI 앱 생성, 라우터 등록, 정적 파일 | inbound, dependencies, core |

- port는 ABC+`@abstractmethod`, 유스케이스는 port를 생성자로 받는다. schema↔dto는 `mappers`, entity↔행은 `row_mappers`, entity↔dto는 유스케이스. 도메인 오류를 HTTP로 바꾸는 일은 inbound만.
- 8단계 파이프라인은 단계별 작은 함수/협력 객체로 나누되 port 밖 추상화는 두지 않는다. 트랜잭션: 턴 저장은 성공했을 때만 repository가 원자적으로 쓴다(오류면 저장 안 함).
- LlmPort는 유스케이스가 쓰는 만큼만: 구조화 생성, 도구 루프, 텍스트 생성(+usage). llm.client의 예외는 outbound에서 도메인/앱 오류로 바꾼다.
- dummy에서 가져오지 않는 것: PostgreSQL/alembic/SQLAlchemy(SQLite 유지), Next.js(빌드 없는 HTML/JS 유지), 다중 BC `apps/`, 스타 문서·knowledge·loop. ORM이 없으므로 `orm_mappers` 대신 `row_mappers`.
- 공개 인터페이스 변경: `RunTurn.execute(session_id, question, contract_id) -> Iterator[Event]`(이벤트 형식과 API 경로·응답은 원래 브리프 그대로), 조립은 `dependencies`.
- 테스트 추가: `tests/test_chatbot_layers.py`(AST로 위 표의 의존 방향 검사 + 위반 예시에서 실제로 실패하는 자기 검사 + 필수 폴더 존재 + 환경 변수 직접 읽기 금지). fake는 output port 위치에서만 쓴다.

### Task 7: 챗봇 UI·평가·문서
**Files:** Create `chatbot/static/index.html`, `chatbot/static/app.js`, `chatbot/static/style.css`, `chatbot/eval/scenarios.json`, `chatbot/eval/run_eval.py`, `chatbot/eval/history.csv`, `docs/decisions.md`, `docs/architecture.md`, `docs/prompts.md`, `README.md`, `tests/test_chatbot_eval.py`
**Interfaces — Consumes:** Task 6 API. 구조는 Task 6의 "구조 개정"(헥사고날)을 따른다.

- [ ] Step 1: UI: 좌측 계약·세션, 가운데 대화(단계 진행, 상태 배지, 조건 대조표, 고객 안내 멘트), 우측 근거 원문(쪽·조항·quote 하이라이트), 상담 요약 버튼, usage/cache 표시, 키 없음 배너. 모든 텍스트는 textContent로 렌더(innerHTML에 동적 값 금지). 키보드 조작, 900px 이하 단일 열.
- [ ] Step 2: scenarios.json: 멀티턴 8개(각 3턴 이상; 보장·면책·특약 구분·되묻기·약관 외·지시문 주입 포함; 기대 조항/상태). run_eval.py: 검색 적중, 상태 일치, 인용 유효율, judge 0·1·2, 지연·토큰·캐시 비율 → `chatbot/eval/report.html` + history.csv. 채점 집계 함수 단위 테스트.
- [ ] Step 3: 서버를 실제로 띄워 `/`, `/api/health`, 키 없는 턴(친절한 error 이벤트)을 확인. 키가 있으면 전체 평가 → 문제 1개 이상 개선 → 재평가로 history 2행.
- [ ] Step 4: README(설치·실행 순서·산출물 표·미실행 항목), architecture, prompts, decisions(파서, 청킹, 임베딩, Vector DB, BM25 토크나이저, 융합, 리랭커, LLM, 웹 프레임워크, 저장소: 기준·대안·트레이드오프·면접 한 줄). 수치는 runs.csv 등 실측만.
- [ ] Step 5: 전체 테스트·커밋.
