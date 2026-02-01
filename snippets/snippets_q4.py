from dataclasses import dataclass
from typing import List, Dict


# 1. State definition
@dataclass
class State:
    query: str
    chunks: List[Dict] = None
    cited_chunks: List[Dict] = None
    verdict: str = ""
    answer: str = ""
    retries: int = 0


# 2. Node functions
def retrieve_node(state, retriever, k=5):
    """Retrieve top-k chunks."""
    state.chunks = retriever(state.query, k=k)
    return state


def safety_node(state, injection_detector):
    """Remove suspicious chunks."""
    if not state.chunks:
        return state

    state.chunks = [
        c for c in state.chunks
        if not injection_detector(c.get("text", ""))
    ]
    return state


def verify_node(state, verifier):
    """
    Decide whether evidence is sufficient.
    verifier returns (ok, cited_chunks)
    """
    ok, cited = verifier(state.query, state.chunks)
    state.verdict = "ok" if ok else "insufficient"
    state.cited_chunks = cited
    return state


def answer_node(state, answerer):
    """Generate final answer."""
    if state.verdict == "ok":
        state.answer = answerer(state.query, state.cited_chunks)
    else:
        state.answer = "cannot find in sources"
    return state


# 3. Conditional routing logic
def run_graph_pipeline(query, retriever, verifier, answerer, injection_detector,
                       max_retries=2):

    state = State(query=query)

    while state.retries <= max_retries:

        state = retrieve_node(state, retriever)
        state = safety_node(state, injection_detector)
        state = verify_node(state, verifier)

        if state.verdict == "ok":
            break

        state.retries += 1

    state = answer_node(state, answerer)

    return state.answer