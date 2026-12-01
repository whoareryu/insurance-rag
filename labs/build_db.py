"""실습 3: chunks.jsonl을 e5-small로 임베딩해 Chroma(labs/chroma_db)에 저장한다.

사용: .venv/bin/python labs/build_db.py   (항상 컬렉션을 지우고 다시 만든다)
"""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import search  # noqa: E402


def build() -> int:
    import chromadb

    chunks = search.load_chunks()
    if search.DB_PATH.exists():
        shutil.rmtree(search.DB_PATH)
    client = chromadb.PersistentClient(path=str(search.DB_PATH))
    col = client.create_collection(search.COLLECTION, metadata={"hnsw:space": "cosine"})
    vecs = search.embed([c["text"] for c in chunks], "passage: ")
    # Chroma 메타데이터는 None을 받지 않으므로 clause가 없으면 빈 문자열
    metas = [{"page": c["page"], "section": c["section"], "clause": c["clause"] or ""} for c in chunks]
    col.add(ids=[c["chunk_id"] for c in chunks], embeddings=vecs.tolist(),
            documents=[c["text"] for c in chunks], metadatas=metas)
    search._collection.cache_clear()
    return col.count()


def db_matches_chunks() -> bool:
    """DB가 있고 청크 id가 chunks.jsonl과 같으면 True."""
    import chromadb

    if not search.DB_PATH.exists():
        return False
    try:
        col = chromadb.PersistentClient(path=str(search.DB_PATH)).get_collection(search.COLLECTION)
        return set(col.get()["ids"]) == {c["chunk_id"] for c in search.load_chunks()}
    except Exception:
        return False


if __name__ == "__main__":
    print(f"저장 완료: {build()}개 청크 -> {search.DB_PATH}")
