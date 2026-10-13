"""Context assembly (char-budget capped) + typhoon generation call."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config  # noqa: E402
from common.ollama_client import generate  # noqa: E402
from generation.prompts import GENERATION_SYSTEM_PROMPT, format_context_block  # noqa: E402

# Keeps total prompt (passages + question) comfortably inside typhoon's
# context window even at top_k=10 passages.
PASSAGE_TEXT_CAP = 1200


def generate_answer(question, passages):
    """passages: ranked list of {docid, case_number, year, law, text}."""
    capped = [{**p, "text": p["text"][:PASSAGE_TEXT_CAP]} for p in passages]
    context_block = format_context_block(capped)
    prompt = GENERATION_SYSTEM_PROMPT.format(context_block=context_block, question=question)
    answer, elapsed = generate(prompt, config.GEN_MODEL, temperature=0.2)
    return answer.strip(), elapsed
