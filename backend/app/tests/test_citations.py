from backend.app.retrieval.citations import format_citations_markdown
from backend.app.schemas.models import Citation


def test_citation_markdown_contains_required_fields():
    citations = [
        Citation(source_id="S1", doc_name="doc.md", chunk_id="abc:000001", page=2, section="Intro"),
        Citation(source_id="S2", doc_name="doc2.pdf", chunk_id="def:000003", page=5, section=None),
    ]
    md = format_citations_markdown(citations)
    assert "[S1]" in md
    assert "doc.md" in md
    assert "abc:000001" in md
    assert "page 2" in md
    assert "Intro" in md
    assert "[S2]" in md
    assert "doc2.pdf" in md
