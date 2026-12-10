from app.chunking import split_into_chunks

def test_chunks_nonempty_and_positions():
    text = "Paragraph one. " * 30 + "\n\n" + "Paragraph two. " * 30
    chunks = split_into_chunks(text, size=250, overlap=30)
    assert chunks
    assert all(c.text.strip() for c in chunks)
    assert [c.position for c in chunks] == list(range(len(chunks)))

def test_invalid_overlap():
    try:
        split_into_chunks("hello", size=100, overlap=100)
    except ValueError:
        return
    assert False, "Expected ValueError"
