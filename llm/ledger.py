"""유료 호출 비용 장부. runs/llm_ledger.jsonl(gitignore)에 호출마다 사용량·비용·누적을 남긴다.

보내기 전에 최악 비용을 예약(reserve)하고 끝나면 실제 비용으로 정산(settle)한다. 정산되지 않은 예약은
그대로 지출로 센다. 프롬프트·답변·키는 기록하지 않는다. 장부가 깨졌으면 호출을 막는다(fail closed).
"""
import fcntl
import json
import math
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from llm.errors import BudgetExceededError, LedgerError

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "runs" / "llm_ledger.jsonl"
MAX_RUN_USD = 2.0    # 실행(프로세스) 1회 상한
MAX_TOTAL_USD = 5.0  # 프로젝트 전체 상한
RUN_ID = uuid.uuid4().hex[:12]  # 프로세스마다 하나


def _valid_cost(usd) -> bool:
    return isinstance(usd, (int, float)) and not isinstance(usd, bool) and math.isfinite(usd) and usd >= 0


class Ledger:
    def __init__(self, path: Path | None = None, run_id: str | None = None,
                 max_run: float = MAX_RUN_USD, max_total: float = MAX_TOTAL_USD):
        self.path = Path(path or DEFAULT_PATH)
        self.run_id = run_id or RUN_ID
        self.max_run = min(max_run, max_total)
        self.max_total = max_total

    @contextmanager
    def _locked(self):
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a+", encoding="utf-8") as f:
                fcntl.flock(f, fcntl.LOCK_EX)
                yield f
        except OSError:
            raise LedgerError(f"비용 장부({self.path.name})를 읽거나 쓸 수 없어 호출을 막았습니다. 폴더 권한을 확인하세요.") from None

    def _costs(self, f) -> dict[str, tuple[str, float]]:
        """호출 id → (run_id, 비용). 정산이 있으면 정산값, 없으면 예약값."""
        costs: dict[str, tuple[str, float]] = {}
        f.seek(0)
        try:
            for line in f:
                row = json.loads(line)
                usd = row["cost_usd"]
                if row["event"] not in ("reserve", "settle") or not _valid_cost(usd):
                    raise ValueError
                costs[row["id"]] = (row["run_id"], float(usd))
        except (ValueError, KeyError, TypeError):
            raise LedgerError(f"비용 장부({self.path})가 깨져 누적 비용을 알 수 없어 호출을 막았습니다. "
                              "내용을 확인해 고친 뒤 다시 실행하세요.") from None
        return costs

    def _append(self, f, row: dict) -> None:
        if not (_valid_cost(row["cost_usd"]) and _valid_cost(row["total_usd"])):
            raise LedgerError("비용 값이 올바르지 않아 장부에 쓰지 않았습니다(예약한 최악 비용은 그대로 셉니다).")
        row = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "run_id": self.run_id, **row}
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()

    def total(self, run_id: str | None = None) -> float:
        """누적 비용($). run_id를 주면 그 실행만."""
        with self._locked() as f:
            return sum(c for r, c in self._costs(f).values() if run_id in (None, r))

    def reserve(self, model: str, worst_usd: float, call_id: str | None = None) -> str:
        """상한을 넘지 않을 때만 최악 비용을 예약하고 호출 id를 돌려준다. call_id를 주면 그 호출의 예약을 새 값으로 늘린다."""
        if not _valid_cost(worst_usd):
            raise LedgerError("예약할 비용 값이 올바르지 않아 호출하지 않았습니다.")
        with self._locked() as f:
            costs = self._costs(f)
            costs.pop(call_id, None)
            total = sum(c for _, c in costs.values())
            run = sum(c for r, c in costs.values() if r == self.run_id)
            for name, spent, cap in (("실행 1회", run, self.max_run), ("프로젝트 전체", total, self.max_total)):
                if spent + worst_usd > cap + 1e-9:
                    raise BudgetExceededError(
                        f"Claude 비용 상한({name} ${cap:.2f})에 걸려 호출하지 않았습니다. "
                        f"지금까지 ${spent:.4f}, 이번 호출 최대 예상 ${worst_usd:.4f}입니다.")
            call_id = call_id or uuid.uuid4().hex
            self._append(f, {"event": "reserve", "id": call_id, "model": model, "cost_usd": worst_usd,
                             "total_usd": total + worst_usd})
            return call_id

    def settle(self, call_id: str, cost_usd: float, **detail) -> None:
        if not _valid_cost(cost_usd):
            raise LedgerError("비용 값이 올바르지 않아 장부에 쓰지 않았습니다(예약한 최악 비용은 그대로 셉니다).")
        with self._locked() as f:
            costs = self._costs(f)
            costs[call_id] = (self.run_id, cost_usd)
            self._append(f, {"event": "settle", "id": call_id, "cost_usd": cost_usd,
                             "total_usd": sum(c for _, c in costs.values()), **detail})
