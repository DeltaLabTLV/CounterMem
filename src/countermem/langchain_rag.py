from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_text_corpus(
    corpus_dir: Path,
    *,
    glob: str = "*.txt",
    encoding: str = "utf-8",
    max_files: Optional[int] = None,
) -> List[Document]:
    corpus_dir = Path(corpus_dir)
    files = sorted(corpus_dir.glob(glob))
    if max_files is not None:
        files = files[: int(max_files)]

    docs: List[Document] = []
    for p in files:
        try:
            text = p.read_text(encoding=encoding, errors="ignore")
        except Exception:
            continue
        if not text.strip():
            continue
        docs.append(Document(page_content=text, metadata={"source": str(p)}))
    return docs


def chunk_documents(
    docs: Sequence[Document],
    *,
    chunk_size: int = 900,
    chunk_overlap: int = 120,
) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=int(chunk_size),
        chunk_overlap=int(chunk_overlap),
        separators=["\n\n", "\n", " ", ""],
    )
    return splitter.split_documents(list(docs))


def corpus_fingerprint(docs: Sequence[Document]) -> str:
    h = hashlib.sha256()
    for d in docs:
        h.update((d.metadata.get("source", "") + "\n").encode("utf-8", errors="ignore"))
    return h.hexdigest()[:16]


@dataclass(frozen=True)
class RetrievalConfig:
    retriever: str  # bm25|faiss
    k: int = 5
    rerank: bool = False


def build_bm25_retriever(chunks: Sequence[Document], *, k: int):
    from langchain_community.retrievers import BM25Retriever

    try:
        r = BM25Retriever.from_documents(list(chunks))
    except ImportError as exc:
        raise ImportError(
            "BM25Retriever requires `rank-bm25`. Install it (pip install rank-bm25) "
            "or use --retriever faiss."
        ) from exc
    r.k = int(k)
    return r


def build_faiss_vectorstore(
    chunks: Sequence[Document],
    *,
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
):
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_community.vectorstores import FAISS

    embeddings = HuggingFaceEmbeddings(model_name=embedding_model_name)
    return FAISS.from_documents(list(chunks), embeddings), embeddings


def save_faiss(vectorstore, embeddings, out_dir: Path) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(out_dir))
    # store model name for later loading
    (out_dir / "embeddings_model.txt").write_text(
        getattr(embeddings, "model_name", "") or "", encoding="utf-8"
    )


def load_faiss(index_dir: Path, *, embedding_model_name: Optional[str] = None):
    from langchain_community.embeddings import HuggingFaceEmbeddings
    from langchain_community.vectorstores import FAISS

    index_dir = Path(index_dir)
    if embedding_model_name is None:
        p = index_dir / "embeddings_model.txt"
        if p.exists():
            embedding_model_name = p.read_text(encoding="utf-8").strip() or None
    embedding_model_name = embedding_model_name or "sentence-transformers/all-MiniLM-L6-v2"
    embeddings = HuggingFaceEmbeddings(model_name=embedding_model_name)
    vs = FAISS.load_local(str(index_dir), embeddings, allow_dangerous_deserialization=True)
    return vs, embeddings


def vectorstore_as_retriever(vectorstore, *, k: int):
    return vectorstore.as_retriever(search_kwargs={"k": int(k)})


def rerank_docs_simple(question: str, docs: Sequence[Document]) -> List[Document]:
    # Lightweight rerank without extra models: token overlap with question.
    import re

    def tok(s: str):
        return set(re.findall(r"[a-z0-9]+", (s or "").lower()))

    q = tok(question)
    scored = []
    for d in docs:
        dt = tok(d.page_content)
        score = len(q & dt) / (len(q) + 1e-9)
        scored.append((score, d))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [d for _, d in scored]


def ensure_cache_dir(path: Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path
