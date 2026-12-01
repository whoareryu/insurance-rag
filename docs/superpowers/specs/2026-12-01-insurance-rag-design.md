# 보험 약관 RAG 프로젝트 설계

## 의도
2주차 강의자료 중 Kaggle 보너스 과제 **앞까지** 전부 구현한다: RAG 맛보기, 실습 1~7, Baseline, 약관 검색 대회, 상담사용 멀티턴 챗봇.
"무엇을 바꿔서 점수가 어떻게 변했는지"와 기술 선택 이유를 설명할 수 있는 상태가 성공 기준이다.

## 비목표 / 실패 조건
- Kaggle 과제, 고급 기법 부록(GraphRAG 등), 배포, 리더보드 업로드(사용자가 직접)는 하지 않는다.
- 250문항의 근거를 사람/LLM이 찾아 넣거나 하드코딩하면 실패. 대회 질문을 외부 API로 보내거나 git에 올려도 실패.
- 실행하지 않은 결과를 문서에 수치로 적으면 실패.

## 사용자가 정한 것
- LLM은 Claude API(강의 지정). 키는 사용자가 `.env`의 `ANTHROPIC_API_KEY`에 직접 입력. (처음 Gemini로 정했다가 2026-12-01 사용자가 변경)
- 서브에이전트로 구현. 추가 질문 없이 진행.

## 접근 방식
1. **Claude API (사용자 선택)**: 강의 지정 모델, 구조화 출력·tool use·프롬프트 캐시 측정 가능. 사용료가 든다.
2. **Ollama**: 0원. 한국어 답변·채점 품질과 속도 때문에 제외.
3. **Gemini API**: 한때 선택했으나 사용자가 Claude로 변경. 어느 제공자든 공개 약관, 직접 만든 질문, 가상 계약만 보낸다.

## 제가 정한 것
- 위치 `~/Documents/insurance-rag`, 로컬 git만 사용(원격 없음). Windows `C:\rag`는 `labs/`로 옮긴다. 파일 이름은 강의와 같다.
- 실습은 강의 지정대로 CPU·e5-small·mmarco 리랭커. 대회 검색은 로컬 모델(MPS 허용)만 쓰며 LLM 호출이 없다.
- 평가셋: 청킹과 무관하게 약관 원문에서 seed 고정으로 근거 문장을 뽑아 Claude 서브에이전트가 고객 말투 질문을 작성, tune 70/holdout 30. 채점기는 대회 사이트 규칙을 재현한다.
- 튜닝은 tune으로만 하고 holdout은 최종 선택 뒤 한 번 본다.
- passage는 원문 그대로 500자 이하. 특약명·관·조 제목은 색인용 텍스트에만 덧붙인다(제출 passage 밖).
- 답변 모델과 실습 7 채점은 강의대로 `claude-sonnet-5-5`. 챗봇 평가 채점은 `claude-opus-5-5`(자기 채점 편향을 줄이려고 분리). `.env`의 `CLAUDE_MODEL`/`CLAUDE_JUDGE_MODEL`로 변경.
- 유료 호출은 usage로 비용을 누적 계산하고, 실행 1회 $2·구현 전체 $5를 넘기면 멈춘다.
- 챗봇: FastAPI + SQLite + 빌드 없는 HTML/JS, SSE 스트리밍. 고객 계약은 가상 데이터. 코드 구조는 헥사고날(domain/app/adapter/dependencies, 의존 방향 테스트) — 사용자가 2026-12-01에 챗봇에만 적용하기로 결정. tune에서 코드 구조 자체의 정확도 영향은 0/70이었고 유지보수 목적이다.
- 기술 선택은 `docs/decisions.md`에 ADR(기준·대안·트레이드오프·면접용 한 줄)로 남긴다.

## 챗봇 동작 (한 턴 8단계)
입력(상태+최근 3턴+계약) → 질의 재작성 → 의도 분류(보장 여부/지급 조건/면책/절차/약관 외, few-shot) → function calling 검색(search_policy, get_clause, get_contract; 도구 호출 상한 4) → 근거 판정 0·1·2 → 답변 생성(조건 대조, 조항·페이지 인용) → JSON Schema 출력(answer, citations, answer_status, clarifying_question, state_update, customer_script, conditions) → 화면.
0점이면 되묻기 또는 보류, 약관 외는 답변 불가. 인용 quote는 코드로 원문 대조하고, 유효한 인용이 하나도 없으면 답변을 내보내지 않는다. 문서·도구 결과 안의 지시문은 따르지 않는다.
CoT는 내부 추론 노출이 아니라 `conditions`(조건·충족 여부·근거)로 남긴다. 선택 기능: SSE, 근거 하이라이트, 상담 요약 저장, 고객 안내 멘트, cache 토큰 기록.

## 제출물
실행 코드, submission.json, Run 기록 표, 발표 메모, 챗봇, 평가·개선 히스토리(HTML 및 CSV), README·구조·모델·프롬프트 문서.
