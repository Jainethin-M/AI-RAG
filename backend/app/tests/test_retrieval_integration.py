from pathlib import Path
from uuid import uuid4

from backend.app.core.config import Settings
from backend.app.retrieval.embedder import HashEmbedder
from backend.app.retrieval.keyword_index import KeywordIndex
from backend.app.retrieval.retriever import Retriever
from backend.app.storage.doc_store import DocStore, StoredDoc
from backend.app.storage.faiss_store import FaissVectorStore
from backend.app.ingestion.ingest import ingest_to_chunks
from backend.app.llm.extractive_provider import ExtractiveProvider


def test_retrieval_pipeline_end_to_end(tmp_path: Path):
    # settings isolated to temp dir
    settings = Settings(
        DATA_DIR=tmp_path / "data",
        EMBEDDING_PROVIDER="hash",
        VECTOR_STORE="faiss",
        LOGGING="off",
        CHUNK_SIZE=80,
        CHUNK_OVERLAP=10,
        TOP_K=3,
        HYBRID_SEARCH="on",
    )

    # create a tiny doc
    doc_path = tmp_path / "tiny.md"
    doc_path.write_text(
        "# Policy\nRemote work is allowed up to 3 days per week for eligible employees.\n",
        encoding="utf-8",
    )

    doc_store = DocStore(settings=settings)
    embedder = HashEmbedder(dimension=384)
    vector_store = FaissVectorStore(settings=settings, dim=embedder.dim())
    keyword_index = KeywordIndex(settings=settings)
    llm = ExtractiveProvider()

    doc_id = str(uuid4())
    artifacts = ingest_to_chunks(doc_id=doc_id, file_path=doc_path, chunk_size=settings.CHUNK_SIZE, chunk_overlap=settings.CHUNK_OVERLAP)

    doc_store.add_doc(StoredDoc(doc_id=doc_id, doc_name=doc_path.name, source_path=str(doc_path)))
    doc_store.add_chunks(artifacts.chunks)

    embs = embedder.embed_texts([c.text for c in artifacts.chunks])
    vector_store.add(embs, [c.chunk_id for c in artifacts.chunks])

    keyword_index.rebuild(doc_store)

    retriever = Retriever(settings=settings, embedder=embedder, vector_store=vector_store, keyword_index=keyword_index, doc_store=doc_store, llm_provider=llm)

    out = retriever.retrieve("How many remote work days per week are allowed?", top_k=3, hybrid_override=True)
    assert out.results, "Expected at least one result"
    top = out.results[0].chunk.text.lower()
    assert "3 days per week" in top
