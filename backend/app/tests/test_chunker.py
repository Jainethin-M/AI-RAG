from backend.app.ingestion.chunker import chunk_blocks
from backend.app.ingestion.parsers import TextBlock


def test_chunk_overlap_behavior():
    text = " ".join([f"w{i}" for i in range(60)])
    blocks = [TextBlock(text=text, page=1, section="Sec")]

    chunks = chunk_blocks(
        doc_id="doc",
        doc_name="x.md",
        blocks=blocks,
        chunk_size=20,
        chunk_overlap=5,
    )

    assert len(chunks) >= 3
    c0 = chunks[0].text.split()
    c1 = chunks[1].text.split()
    assert len(c0) == 20
    assert len(c1) == 20
    # last 5 words of c0 == first 5 words of c1
    assert c0[-5:] == c1[:5]
