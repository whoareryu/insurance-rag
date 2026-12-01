"""합성 질문(train)으로 리랭커·임베딩을 미세조정한다(로컬, seed 42). 가중치는 .cache/models/에 둔다.

사용: .venv/bin/python contest/train.py mine                             어려운 오답 채굴(.cache/train/groups_clean.json)
     .venv/bin/python contest/train.py reranker --out reranker-clean [--epochs 2] [--lr 1e-5]
     .venv/bin/python contest/train.py dense --out dense-clean [--epochs 2] [--lr 1e-5]
     .venv/bin/python contest/train.py blend --src reranker-clean --alpha 0.5 --out reranker-clean-a50   기본 가중치와 섞기(WiSE-FT)

- devset(tune·holdout)의 정답이 들어 있는 조항, 그와 같은 문구를 나누는 조항의 합성 질문은 학습에서 뺀다. 정답·오답 청크도
  그 글과 겹치면 뺀다. holdout 정답은 이 제외 집합을 만들 때만 읽고, 개수 합계 말고는 출력·저장하지 않는다.
  devset을 읽을 수 없거나 정답을 문서에서 찾지 못하면 학습하지 않고 멈춘다.
- 조기 종료는 합성 valid로만 한다(그래서 valid는 선택에 쓴 값이다).
- 오답: RRF 상위 50개를 기본 리랭커로 다시 매긴 순서에서, 정답이 아닌 것만. 근거를 0.5 이상 담거나 정답 청크와
  사실상 같은(coverage >= 0.7) 청크는 오답에서 뺀다.
"""
import argparse
import hashlib
import json
import random
import shutil
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import pymupdf  # noqa: E402

from contest import synth  # noqa: E402
from contest.sample_evidence import PDF, Unit, is_candidate, read_units  # noqa: E402
from policyrag import index  # noqa: E402
from policyrag.chunk import Chunk  # noqa: E402
from policyrag.retriever import PolicyRetriever, RetrieverConfig  # noqa: E402
from policyrag.scoring import HIT_THRESHOLD, TOP_K, coverage, evaluate  # noqa: E402

SEED = 42
MINE = RetrieverConfig(corpus="clause", max_chars=200, overlap=0, window=500, embed_model=index.BGE_M3, hybrid=True,
                       rerank=True, pool=50, fp16=True)
GROUPS = index.CACHE / "train" / "groups_clean.json"
DEVSET = ROOT / "contest" / "devset.json"
DEVSET_SIZE = 100
NEG_POOL = 15          # 상위 오답 이만큼에서 매 epoch 뽑는다
NEG = 7                # 질문당 오답 수
MAX_LEN = 400
NEG_COVERAGE = 0.5     # 근거를 이 이상 담은 청크는 애매하므로 오답으로 쓰지 않는다


# ---------- devset 정답 제외 ----------
def overlaps(a: str, b: str) -> bool:
    """어느 쪽이든 상대 글의 0.7 이상을 담으면 겹친다."""
    return coverage(a, b) >= HIT_THRESHOLD or coverage(b, a) >= HIT_THRESHOLD


class Exclusion:
    """devset 정답과 겹치는 조항 묶음·글. 화면에 내용이 나오지 않도록 repr에도 담지 않는다."""

    def __init__(self, golds: list[str], units: list[Unit]):
        group = synth.clause_groups(units)
        self._group, bad = group, set()
        for g in golds:
            hit = {group[synth.clause_of(u)] for u in units if overlaps(u.text, g)}
            if not hit:
                raise SystemExit("devset 정답을 문서 단위에서 찾지 못해 제외 집합을 만들 수 없습니다. 학습을 멈춥니다.")
            bad |= hit
        self._bad = bad
        self._texts = golds + [u.text for u in units if group[synth.clause_of(u)] in bad]
        self._memo: dict[str, bool] = {}

    def clause(self, key: tuple[str, str]) -> bool:
        """모르는 조항도 뺀다."""
        return key not in self._group or self._group[key] in self._bad

    def text(self, text: str) -> bool:
        if text not in self._memo:
            self._memo[text] = any(overlaps(text, t) for t in self._texts)
        return self._memo[text]

    def chunk(self, c: Chunk) -> bool:
        return self.text(c.body) or self.text(c.text)


def load_exclusion(path: Path | None = None, units: list[Unit] | None = None) -> Exclusion:
    """devset 전체(tune·holdout)의 정답으로 제외 집합을 만든다. 온전히 읽지 못하면 멈춘다."""
    try:
        rows = json.loads((path or DEVSET).read_text(encoding="utf-8"))
        golds = [g for r in rows for g in r["gold"]]
        complete = len(rows) == DEVSET_SIZE and all(r["gold"] for r in rows) and all(isinstance(g, str) and g.strip() for g in golds)
    except (OSError, ValueError, KeyError, TypeError):
        complete = False
    if not complete:
        raise SystemExit("devset 정답을 온전히 읽을 수 없어 학습을 멈춥니다(제외 집합 없이 학습하지 않습니다).")
    if units is None:
        units = [u for u in read_units(pymupdf.open(PDF)) if is_candidate(u)]
    return Exclusion(golds, units)


# ---------- 채굴 ----------
def split_candidates(gold: list[str], rider: str, ranked: list[Chunk], chunks: list[Chunk],
                     excluded: Exclusion) -> dict | None:
    """질문 하나의 정답·오답 청크 id. 정답 청크가 없거나 제외 대상이면 None.

    정답은 passage가 근거를 담는 청크 가운데 본문이 근거를 가장 많이 담는 것(차이 0.1 이내)이다.
    """
    if any(excluded.text(g) for g in gold):
        return None
    best = {c.id: max(coverage(c.text, g) for g in gold) for c in chunks}
    body = {c.id: max(coverage(c.body, g) for g in gold) for c in chunks}
    hits = [c for c in chunks if best[c.id] >= HIT_THRESHOLD]
    pos = [c for c in hits if c.rider == rider] or hits
    if not pos:
        return None
    top = max(body[c.id] for c in pos)
    pos = [c for c in pos if body[c.id] >= top - 0.1]
    neg = [c for c in ranked if best[c.id] < NEG_COVERAGE
           and not any(coverage(c.body, p.body) >= HIT_THRESHOLD for p in pos) and not excluded.chunk(c)]
    pos = [c for c in pos if not excluded.chunk(c)]
    if not pos or not neg:
        return None
    return {"pos": [c.id for c in pos], "neg": [c.id for c in neg[:NEG_POOL]]}


def mine() -> int:
    excluded = load_exclusion()
    r = PolicyRetriever(MINE)
    train = synth.load("train")
    rows = []
    for q in train:
        if excluded.clause((q["section"], q["heading"])):
            continue
        ranked = [h.chunk for h in r.search(q["question"], MINE.pool)]
        g = split_candidates(q["gold"], q["section"], ranked, r.chunks, excluded)
        if g is not None:
            rows.append({"id": q["id"], "question": q["question"], **g})
    GROUPS.parent.mkdir(parents=True, exist_ok=True)
    GROUPS.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    print(f"합성 질문 묶음: 제외 {len(train) - len(rows)}, 사용 {len(rows)}")
    return 0


def load_groups(chunks: list[Chunk]) -> list[dict]:
    """채굴 결과를 읽고, 제외 대상이 하나라도 섞여 있으면 멈춘다."""
    if not GROUPS.exists():
        sys.exit("어려운 오답이 없습니다. 먼저 contest/train.py mine을 실행하세요.")
    groups = json.loads(GROUPS.read_text(encoding="utf-8"))
    excluded, by_id = load_exclusion(), {c.id: c for c in chunks}
    source = {q["id"]: q for q in synth.load("train")}
    for g in groups:
        q = source.get(g["id"])
        if (q is None or excluded.clause((q["section"], q["heading"]))
                or any(excluded.chunk(by_id[i]) for i in g["pos"] + g["neg"])):
            sys.exit("학습 데이터에 제외해야 할 글이 있습니다. contest/train.py mine을 다시 실행하세요.")
    if not groups:
        sys.exit("제외하고 남은 학습 데이터가 없습니다.")
    return groups


def epoch_items(groups: list[dict], epoch: int, n_neg: int) -> list[tuple[str, list[str]]]:
    """(질문, [정답 id, 오답 id…]). epoch마다 다시 뽑고 섞는다(seed 42로 고정)."""
    rng = random.Random(SEED * 1000 + epoch)
    items = []
    for g in groups:
        neg = rng.sample(g["neg"], min(n_neg, len(g["neg"])))
        neg += rng.choices(g["neg"], k=n_neg - len(neg))
        items.append((g["question"], [rng.choice(g["pos"]), *neg]))
    rng.shuffle(items)
    return items


# ---------- 공통 ----------
def seed_all() -> None:
    import torch
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def schedule(step: int, total: int, warmup: int) -> float:
    if step < warmup:
        return (step + 1) / warmup
    return max(0.0, (total - step) / max(1, total - warmup))


def finish(out: Path, log: dict) -> None:
    log["weights_sha256"] = index.revision(index.LOCAL + out.name, out)
    (out / "train_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in log.items() if k != "losses"}, ensure_ascii=False))


def data_hash() -> str:
    return hashlib.sha256(synth.QUESTIONS.read_bytes() + GROUPS.read_bytes()).hexdigest()


def optimizer_for(model, lr: float):
    import torch
    decay = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim > 1]
    plain = [p for n, p in model.named_parameters() if p.requires_grad and p.ndim <= 1]
    return torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": plain, "weight_decay": 0.0}], lr=lr)


# ---------- 리랭커 ----------
def listwise_loss(logits):
    """질문마다 [정답, 오답…] 점수의 softmax 교차 엔트로피(정답은 0번)."""
    import torch
    return torch.nn.functional.cross_entropy(logits, torch.zeros(len(logits), dtype=torch.long, device=logits.device))


def train_reranker(out_name: str, epochs: int, lr: float, accum: int = 8, limit: int | None = None,
                   evaluate_each: bool = True) -> dict:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    seed_all()
    path = index.local_model(index.RERANKER)
    tok = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
    dev = index.device()
    model = AutoModelForSequenceClassification.from_pretrained(str(path), dtype=torch.float32, local_files_only=True).to(dev)
    model.get_input_embeddings().weight.requires_grad_(False)      # 어휘 임베딩은 고정(메모리·과적합)
    model.train()
    r = PolicyRetriever(replace(MINE, rerank=False))
    texts = {c.id: c.index_text for c in r.chunks}
    valid = synth.load("valid")
    cands = {q["id"]: [h.chunk for h in r.search(q["question"], 20)] for q in valid} if evaluate_each else {}
    groups = load_groups(r.chunks)[:limit]
    steps_per_epoch = -(-len(groups) // accum)
    total, opt, step = steps_per_epoch * epochs, optimizer_for(model, lr), 0
    warmup = max(1, total // 10)
    out = index.MODELS / out_name
    log = {"kind": "reranker", "base": index.RERANKER, "epochs": epochs, "lr": lr, "accum": accum, "neg": NEG,
           "max_len": MAX_LEN, "groups": len(groups), "data_sha256": data_hash(), "losses": [], "valid": []}
    best, t0 = -1.0, time.time()
    if evaluate_each:
        best = valid_mrr(model, tok, valid, cands)
        log["valid"].append({"epoch": 0, "mrr5_pool20": best})
        print("epoch 0 valid", best, flush=True)
    for epoch in range(epochs):
        items = epoch_items(groups, epoch, NEG)
        running = 0.0
        for at in range(0, len(items), accum):
            batch = items[at:at + accum]
            for q, ids in batch:
                enc = tok([q] * len(ids), [texts[i] for i in ids], padding=True, truncation="only_second",
                          max_length=MAX_LEN, return_tensors="pt").to(dev)
                with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "mps"):
                    logits = model(**enc).logits.view(1, -1)
                loss = listwise_loss(logits.float()) / len(batch)
                loss.backward()
                running += float(loss.detach())
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            for g in opt.param_groups:
                g["lr"] = lr * schedule(step, total, warmup)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 10 == 0:
                log["losses"].append(round(running / 10, 6))
                print(f"step {step}/{total} loss {running / 10:.4f} {time.time() - t0:.0f}s", flush=True)
                running = 0.0
        if evaluate_each:
            score = valid_mrr(model, tok, valid, cands)
            log["valid"].append({"epoch": epoch + 1, "mrr5_pool20": score})
            print(f"epoch {epoch + 1} valid {score:.4f} {time.time() - t0:.0f}s", flush=True)
            if score <= best:
                continue
            best = score
        log["saved_epoch"] = epoch + 1
        save_model(model, tok, out)
    log["seconds"] = round(time.time() - t0)
    if not (out / "model.safetensors").exists() or "saved_epoch" not in log:
        sys.exit("valid가 기본 모델보다 나아지지 않아 저장하지 않았습니다.")
    finish(out, log)
    return log


def save_model(model, tok, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tok.save_pretrained(out)


def valid_mrr(model, tok, valid: list[dict], cands: dict[str, list[Chunk]]) -> float:
    """후보 20개를 다시 매긴 valid MRR@5(조기 종료용)."""
    import torch
    was, dev = model.training, index.device()
    model.eval()
    found = {}
    with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "mps"):
        for q in valid:
            enc = tok([q["question"]] * len(cands[q["id"]]), [c.index_text for c in cands[q["id"]]], padding=True,
                      truncation="only_second", max_length=1024, return_tensors="pt").to(dev)
            s = model(**enc).logits.view(-1).float().cpu().tolist()
            order = sorted(range(len(s)), key=lambda i: (-s[i], i))[:TOP_K]
            found[q["id"]] = [cands[q["id"]][i].text for i in order]
    model.train(was)
    return evaluate(found, {q["id"]: q["gold"] for q in valid})["mrr5"]


# ---------- 임베딩 ----------
def train_dense(out_name: str, epochs: int, lr: float, batch: int = 8, n_neg: int = 2, temperature: float = 0.02,
                limit: int | None = None) -> dict:
    """bge-m3(CLS·정규화) 대조 학습: 배치 안 다른 정답과 어려운 오답이 모두 오답이다."""
    import torch
    from sentence_transformers import SentenceTransformer
    seed_all()
    st = SentenceTransformer(str(index.local_model(index.BGE_M3)), device=index.device(), local_files_only=True)
    dev = index.device()
    core, tok = st[0].auto_model, st.tokenizer
    core.get_input_embeddings().weight.requires_grad_(False)
    r = PolicyRetriever(replace(MINE, rerank=False, hybrid=False))
    texts = {c.id: c.index_text for c in r.chunks}
    groups = load_groups(r.chunks)[:limit]
    valid = synth.load("valid")
    ok = {g["question"]: set(g["pos"]) for g in groups}
    total = (len(groups) // batch) * epochs
    opt, step, warmup = optimizer_for(core, lr), 0, max(1, total // 10)
    out = index.MODELS / out_name
    log = {"kind": "dense", "base": index.BGE_M3, "epochs": epochs, "lr": lr, "batch": batch, "neg": n_neg,
           "temperature": temperature, "groups": len(groups), "data_sha256": data_hash(), "losses": [], "valid": []}

    def embed(items: list[str]):
        enc = tok(items, padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt").to(dev)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "mps"):
            vec = core(**enc).last_hidden_state[:, 0]
        return torch.nn.functional.normalize(vec.float(), dim=-1)

    def score() -> float:
        core.eval()
        opts = dict(normalize_embeddings=True, batch_size=16, show_progress_bar=False)
        docs = st.encode([c.index_text for c in r.chunks], **opts)
        qs = st.encode([q["question"] for q in valid], **opts)
        order = np.argsort(-(qs @ docs.T), axis=1, kind="stable")[:, :TOP_K]
        core.train()
        found = {q["id"]: [r.chunks[i].text for i in o] for q, o in zip(valid, order)}
        return evaluate(found, {q["id"]: q["gold"] for q in valid})["mrr5"]

    t0, best = time.time(), score()
    log["valid"].append({"epoch": 0, "mrr5": best})
    print("epoch 0 valid", best, flush=True)
    core.train()
    for epoch in range(epochs):
        items, running = epoch_items(groups, epoch, n_neg), 0.0
        for at in range(0, len(items) - batch + 1, batch):
            part = items[at:at + batch]
            ids = [i for _, g in part for i in g[:1]] + [i for _, g in part for i in g[1:]]
            sims = embed([q for q, _ in part]) @ embed([texts[i] for i in ids]).T / temperature
            for a, (q, g) in enumerate(part):          # 다른 질문의 정답이 내 정답이기도 하면 오답에서 뺀다
                for b, i in enumerate(ids):
                    if b != a and i in ok[q]:
                        sims[a, b] = -1e4
            loss = torch.nn.functional.cross_entropy(sims, torch.arange(len(part), device=dev))
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in core.parameters() if p.requires_grad], 1.0)
            for g in opt.param_groups:
                g["lr"] = lr * schedule(step, total, warmup)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step, running = step + 1, running + float(loss.detach())
            if step % 10 == 0:
                log["losses"].append(round(running / 10, 6))
                print(f"step {step}/{total} loss {running / 10:.4f} {time.time() - t0:.0f}s", flush=True)
                running = 0.0
        s = score()
        log["valid"].append({"epoch": epoch + 1, "mrr5": s})
        print(f"epoch {epoch + 1} valid {s:.4f} {time.time() - t0:.0f}s", flush=True)
        if s > best:
            best, log["saved_epoch"] = s, epoch + 1
            st.save_pretrained(str(out))
    log["seconds"] = round(time.time() - t0)
    if "saved_epoch" not in log:
        sys.exit("valid가 기본 모델보다 나아지지 않아 저장하지 않았습니다.")
    finish(out, log)
    return log


# ---------- 섞기 ----------
def blend_state(base: dict, tuned: dict, alpha: float) -> dict:
    """(1-alpha)*base + alpha*tuned."""
    if base.keys() != tuned.keys():
        raise ValueError("가중치 이름이 다릅니다")
    return {k: base[k] + (tuned[k] - base[k]) * alpha if base[k].is_floating_point() else tuned[k] for k in base}


def blend(src: str, alpha: float, out_name: str) -> int:
    import torch
    from transformers import AutoModelForSequenceClassification
    src_path, out = index.local_model(index.LOCAL + src), index.MODELS / out_name
    load = lambda p: AutoModelForSequenceClassification.from_pretrained(str(p), dtype=torch.float32, local_files_only=True)  # noqa: E731
    base, tuned = load(index.local_model(index.RERANKER)), load(src_path)
    tuned.load_state_dict(blend_state(base.state_dict(), tuned.state_dict(), alpha))
    shutil.copytree(src_path, out, dirs_exist_ok=True)
    tuned.save_pretrained(out)
    finish(out, {"kind": "blend", "src": src, "alpha": alpha})
    return 0


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["mine", "reranker", "dense", "blend"])
    p.add_argument("--out")
    p.add_argument("--src")
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--limit", type=int)
    p.add_argument("--no-eval", action="store_true")
    a = p.parse_args(argv)
    if a.cmd == "mine":
        return mine()
    if not a.out:
        p.error("--out이 필요합니다")
    if a.cmd == "reranker":
        train_reranker(a.out, a.epochs, a.lr, limit=a.limit, evaluate_each=not a.no_eval)
    elif a.cmd == "dense":
        train_dense(a.out, a.epochs, a.lr, limit=a.limit)
    else:
        return blend(a.src, a.alpha, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
