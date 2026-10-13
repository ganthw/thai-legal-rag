"""
Thai sentence segmentation + greedy chunk packing for Level 2 (passage
chunking of `long_text`).

Uses pythainlp's crfcut engine (needs python-crfsuite) rather than the
naive whitespace/newline engine, which over-splits Thai text on every
space instead of at sentence boundaries.
"""
from pythainlp.tokenize import sent_tokenize


def segment_sentences(text):
    if not text:
        return []
    return sent_tokenize(text, engine="crfcut")


def pack_sentences_into_chunks(sentences, char_target=1000, char_overlap=150):
    """
    Greedily pack sentences into chunks of ~char_target chars, carrying the
    trailing ~char_overlap chars (last 1-2 sentences) forward into the next
    chunk so cross-sentence reasoning isn't severed at a hard boundary.

    A single sentence longer than 1.5x char_target (run-on legal prose with
    no internal punctuation) is hard-split by character windows as a
    fallback, since crfcut has no smaller unit to split on.
    """
    chunks = []
    current = []          # sentences in the in-progress chunk (may include carried-over overlap)
    current_len = 0
    has_new_content = False  # True once a sentence beyond the carried-over overlap has been added

    def emit():
        nonlocal has_new_content
        if has_new_content and current:
            chunks.append("".join(current))
        has_new_content = False

    def start_overlap():
        nonlocal current, current_len
        overlap_sents, overlap_len = [], 0
        for s in reversed(current):
            if overlap_len + len(s) > char_overlap and overlap_sents:
                break
            overlap_sents.insert(0, s)
            overlap_len += len(s)
        current, current_len = overlap_sents, overlap_len

    for sent in sentences:
        if len(sent) > char_target * 1.5:
            emit()
            current, current_len = [], 0
            stride = char_target - char_overlap if char_target > char_overlap else char_target
            for i in range(0, len(sent), stride):
                piece = sent[i:i + char_target]
                if piece:
                    chunks.append(piece)
            continue

        current.append(sent)
        current_len += len(sent)
        has_new_content = True

        if current_len >= char_target:
            emit()
            start_overlap()

    if has_new_content:
        emit()

    return chunks


def chunk_long_text(text, char_target=1000, char_overlap=150):
    """Convenience wrapper: text -> list of chunk strings."""
    sentences = segment_sentences(text)
    if not sentences:
        return []
    return pack_sentences_into_chunks(sentences, char_target, char_overlap)
