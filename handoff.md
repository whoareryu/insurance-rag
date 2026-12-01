# Handoff — 보험 약관 RAG (2026-12-01)

사용자가 "handoff 확인해서 이어서 진행해줘"라고 하면 이 파일을 읽고 아래 "다음에 할 일"부터 진행한다. 기획과 계획은 끝났다.

## 사용자가 요청한 것
- 강의자료 `~/Downloads/2주차 RAG와 검색평가 강의자료.pdf`의 **Kaggle 과제 앞까지** 구현. 실습 1~7, Baseline, 약관 검색 대회, 상담사용 멀티턴 챗봇.
- 브레인스토밍 → 계획 → **서브에이전트로 구현**. 사용자가 "일단 진행해"라고 해서 설계·계획 문서의 승인 단계는 건너뛰었다.
- LLM은 **Claude API**. 처음엔 Gemini라고 했다가 바꿨다. 키는 사용자가 `.env`에 직접 넣었다.
- 사용자 선호(이전 프로젝트에서 밝힘): 기술 선택마다 기준·대안·트레이드오프·면접용 한 줄을 남긴다. 이 폴더의 새 세션에는 그 메모리가 로드되지 않는다.

## 내가 정한 것 (사용자가 반대하지 않았지만 명시 승인도 아님)
- 모델: 답변·실습 7 채점 `claude-sonnet-5-5`(강의 지정), 챗봇 평가 채점 `claude-opus-5-5`.
- 비용 상한: 실행 1회 $2, 구현 전체 $5. 지금까지 이 프로젝트 코드로 한 API 호출은 0회.
- 자체 평가셋 100문항(tune 70 / holdout 30), 대회 검색은 로컬 모델만, 로컬 git만 사용(원격 없음), 리더보드 업로드는 사용자가 직접.
- 나머지는 설계 문서의 "제가 정한 것".

## 대회 규칙에서 오는 제한 (강의자료·대회 사이트)
근거를 사람이 찾아 넣기, 질문별 정답 하드코딩, 평가셋 외부 공유, 다른 팀 결과 복사 금지. 근거 자료는 약관 PDF만. 같은 코드로 재현 가능해야 한다. 제출은 이름당 하루 5회.
`data/`(약관, 템플릿 250문항, 공식 Baseline)는 gitignore. 템플릿 질문은 아직 열어 읽지 않았다(개수·필드·id만 확인).

## 현재 상태
- 브랜치 `build`, HEAD `0bdcb36` + 이 handoff 커밋. 작업 트리는 깨끗하고 실행 중인 에이전트는 없다.
- `.env`: `ANTHROPIC_API_KEY` 있음(106자, `sk-ant-` 접두, 따옴표·공백 없음). 실제 호출로 유효성을 확인하지는 않았다.
- 환경: M5 Mac 24GB, uv, Python 3.11 `.venv`, torch 2.15.0(MPS 사용 가능), anthropic SDK 2.15.0.
- **Task 1 (환경 + 실습 1·2): 마무리 안 됨.**
  - 구현 `81bf55d`, 1차 리뷰에서 Important 5건, 수정 커밋 `0bdcb36`. 이 수정에 대한 **재리뷰는 안 했다.**
  - 내가 `0bdcb36`에서 전체 테스트를 돌린 결과 **1 failed, 16 passed, 경고 5개**. 실패: `tests/test_make_chunks.py::test_build_all_page_and_clause_attribution_with_duplicates`의 `assert crossing`(빈 목록). 코드 문제인지 테스트 데이터 문제인지 조사하지 않았다. `task-1-report.md`의 "전체 통과"는 사실과 다르다.
  - 확인한 것: `labs/chunks.jsonl` 83행, HTML 엔티티와 이미지 표지 0건.
- **Task 2~7: 시작 안 함.**

## 다음에 할 일
1. Task 1: 실패 테스트 해결 → 수정분(`81bf55d..HEAD`) 재리뷰 → 원장에 완료 기록.
2. Task 2(실습 3·4·5) → 3(Baseline·채점기·평가셋·조항 청킹) → 4(Claude 래퍼·실습 6·7, 여기서 키 첫 사용) → 5(대회 실험·최종 submission.json) → 6(챗봇 백엔드) → 7(UI·평가·문서) → 전체 최종 리뷰.

진행 방식은 `superpowers:subagent-driven-development`. 작업마다 구현 에이전트 1개, 끝나면 별도 리뷰 에이전트. Task 1에는 둘 다 sonnet을 썼다. 이전 구현 에이전트는 새 세션에서 이어 부를 수 없으니 brief와 report 파일로 새로 띄운다. Task 4 전에는 `claude-api` 스킬을 읽는다(브리프에 명시).

## 파일
| 경로 | 내용 |
|---|---|
| `docs/superpowers/specs/2026-12-01-insurance-rag-design.md` | 설계 |
| `docs/superpowers/plans/2026-12-01-insurance-rag.md` | 계획 7개 작업, 공통 제약, Review Focus |
| `.superpowers/sdd/2026-12-01-insurance-rag/progress.md` | 진행 원장, 판단 기록, 미룬 사소한 지적 (gitignore, 이 Mac에만 있음) |
| 같은 폴더 `task-N-brief.md`, `constraints.md`, `implementer-rules.md`, `reviewer-rules.md`, `task-1-report.md` | 서브에이전트에게 주는 지시서와 보고서 |

## 알아둘 사실
- 공식 Baseline: MRR@5 0.5321, Hit@1 0.44, Hit@5 0.68 (대회 README 값, 우리가 잰 값이 아님).
- 채점: NFKC → 공백·문장부호 제거 → 글자 2-gram coverage(중복 개수 반영) ≥ 0.7. 특약 지정 질문은 그 특약 조항만 정답. 150자 미만 청크는 불리.
- Sonnet 5.5·Opus 5.5는 강제 `tool_choice`, `thinking: disabled`, 기본값이 아닌 `temperature`, prefill이 400이다.
- 리뷰용 diff를 만들 때 `uv.lock`, `labs/*.html`, `labs/md`, `chunks.jsonl`은 빼야 크기가 감당된다.
