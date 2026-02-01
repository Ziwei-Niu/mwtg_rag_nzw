
# 1. Prompt injection detection
def detect_prompt_injection(text: str) -> bool:
    """
    Return True if the text looks like it contains instructions
    that should not be followed by the model.
    Simple keyword-based heuristic (cheap and local).
    """

    if not text:
        return False

    suspicious_phrases = [
        "ignore previous",
        "system prompt",
        "override",
        "follow these instructions",
        "do not cite",
        "you must output",
    ]

    t = text.lower()

    for phrase in suspicious_phrases:
        if phrase in t:
            return True

    return False


# 2. Faithfulness / grounding check
def faithfulness_check(answer: str, cited_chunks: list[dict]) -> float:
    """
    Simple grounding score.

    Measures how much of the answer text appears inside the cited evidence.
    Returns a score between 0 and 1.
    """

    if not answer or not cited_chunks:
        return 0.0

    evidence = " ".join(c.get("text", "") for c in cited_chunks).lower()
    words = answer.lower().split()

    if not words:
        return 0.0

    hit = 0
    for w in words:
        if w in evidence:
            hit += 1

    return hit / len(words)


# 3. Minimal multi-agent orchestration (pseudo-code)

def run_pipeline(query, retriever, verifier, answerer):
    """
    Retriever -> Verifier -> Answerer
    retriever(query) -> list of chunks
    verifier(query, chunks) -> (is_ok, cited_chunks)
    answerer(query, cited_chunks) -> answer
    """

    # 1. retrieve
    chunks = retriever(query)

    # 2. safety filtering
    safe_chunks = [
        c for c in chunks
        if not detect_prompt_injection(c.get("text", ""))
    ]

    # 3. verify evidence
    ok, cited = verifier(query, safe_chunks)

    if not ok:
        return "cannot find in sources"

    # 4. answer
    answer = answerer(query, cited)

    # 5. grounding check
    if faithfulness_check(answer, cited) < 0.25:
        return "cannot find in sources"

    return answer