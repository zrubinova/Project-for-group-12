"""System C: our RAG engine (Member 2).

    from wikirag.rag import answer
    result = answer("Who founded the Normans?")
    print(result.answer, result.citations)

How one question is answered
  1. retrieve()   - find the 5 most similar Wikipedia chunks (Member 1's index)
  2. threshold    - if even the best chunk is a poor match, refuse without calling the LLM
  3. prompt       - give Phi-3 the numbered passages and strict rules
  4. LLM          - Phi-3 via Ollama, temperature 0 (same answer every time)
  5. parse        - read the answer and the [n] citations out of the reply

`answer_from_hits()` does steps 3-5 for any list of passages, so System B (BM25 +
LLM) can reuse exactly the same prompt and parser with a different retriever.
"""

import re
import time
from functools import lru_cache

from llama_index.core.llms import ChatMessage
from llama_index.llms.ollama import Ollama

from wikirag.config import (
    DEFAULT_INDEX,
    DEFAULT_SIZE,
    OLLAMA_MODEL,
    SIM_THRESHOLD,
    TOP_K,
)
from wikirag.contracts import Hit, Result

REFUSAL = "I don't know"

SYSTEM_PROMPT = """You answer questions using ONLY the numbered Wikipedia passages you are given.

Rules:
1. Use only facts stated in the passages. Never use your own knowledge.
2. If the passages do not clearly answer the question, reply exactly: Answer: I don't know
3. Keep the answer as short as possible: the few words from the passage that answer the question (a name, date, number or short phrase), not a full sentence.
4. After the answer, list the numbers of the passages you used.

Reply in exactly this format and nothing else:
Answer: <short answer>
Sources: [<number>], [<number>]"""


# Opt-in "detailed" mode (cli.py --detailed). Same grounding rules, but a full explanation
# instead of a short phrase. The evaluation pipeline never uses it: it keeps SYSTEM_PROMPT.
DETAILED_SYSTEM_PROMPT = """You answer questions using ONLY the numbered Wikipedia passages you are given.

Rules:
1. Use only facts stated in the passages. Never use your own knowledge.
2. If the passages do not clearly answer the question, reply exactly: Answer: I don't know
3. Give a detailed answer of 3 to 6 sentences: state the direct answer first, then add the relevant context, background and supporting details found in the passages. Do not add anything the passages do not say.
4. After the answer, list the numbers of the passages you used.

Reply in exactly this format and nothing else:
Answer: <detailed answer>
Sources: [<number>], [<number>]"""

SHORT_MAX_TOKENS = 64
DETAILED_MAX_TOKENS = 400


@lru_cache(maxsize=2)
def llm(max_tokens: int = SHORT_MAX_TOKENS) -> Ollama:
    return Ollama(
        model=OLLAMA_MODEL,
        temperature=0.0,
        request_timeout=180.0,
        context_window=4096,
        additional_kwargs={"seed": 0, "num_predict": max_tokens},  # cap runaway output
    )


def build_messages(question: str, hits: list[Hit], system_prompt: str = SYSTEM_PROMPT) -> list[ChatMessage]:
    passages = "\n\n".join(f"[{i}] ({h.title}) {h.text}" for i, h in enumerate(hits, start=1))
    user = f"Passages:\n\n{passages}\n\nQuestion: {question}"
    return [ChatMessage(role="system", content=system_prompt), ChatMessage(role="user", content=user)]


_REFUSAL_RE = re.compile(r"\b(i\s+(?:don'?t|do\s+not)\s+know|not\s+(?:mentioned|stated|provided|given)|"
                         r"(?:passages|context)\s+do(?:es)?\s+not)", re.IGNORECASE)
_ANSWER_RE = re.compile(r"answer\s*:\s*(.*?)(?:\n|sources?\s*:|$)", re.IGNORECASE | re.DOTALL)
_ANSWER_LONG_RE = re.compile(r"answer\s*:\s*(.*?)(?:\n\s*sources?\s*:|$)", re.IGNORECASE | re.DOTALL)
_SOURCES_RE = re.compile(r"sources?\s*:(.*)", re.IGNORECASE | re.DOTALL)
_CITE_RE = re.compile(r"\[(\d+)\]")


def parse_response(text: str, hits: list[Hit], detailed: bool = False) -> tuple[str, bool, list[int]]:
    """Return (answer, refused, cited chunk_ids) from the raw LLM reply.

    Tolerant of small format slips: missing "Answer:" label, sources written inline,
    curly apostrophes. Citation numbers that do not match a passage are dropped.
    """
    text = text.replace("’", "'").strip()
    if detailed:
        # Multi-sentence answer: keep everything between "Answer:" and "Sources:".
        m = _ANSWER_LONG_RE.search(text)
        ans = (m.group(1) if m else text).strip()
        ans = re.sub(r"[ \t]*\[\d+\]", "", ans).strip()
        # A long answer may legitimately say "not mentioned"; only judge its opening.
        refused = not ans or bool(_REFUSAL_RE.search(ans[:60]))
    else:
        m = _ANSWER_RE.search(text)
        ans = (m.group(1) if m else text.split("\n")[0]).strip()
        ans = _CITE_RE.sub("", ans).strip().strip(".").strip()
        refused = not ans or bool(_REFUSAL_RE.search(ans))

    if refused:
        return "", True, []

    src = _SOURCES_RE.search(text)
    numbers = _CITE_RE.findall(src.group(1) if src else text)
    cited = []
    for n in map(int, numbers):
        if 1 <= n <= len(hits) and hits[n - 1].chunk_id not in cited:
            cited.append(hits[n - 1].chunk_id)
    return ans, False, cited


def answer_from_hits(question: str, hits: list[Hit], detailed: bool = False) -> Result:
    """Steps 3-5: prompt the LLM with these passages and parse its reply."""
    t = time.perf_counter()
    prompt, max_tokens = ((DETAILED_SYSTEM_PROMPT, DETAILED_MAX_TOKENS) if detailed
                          else (SYSTEM_PROMPT, SHORT_MAX_TOKENS))
    reply = llm(max_tokens).chat(build_messages(question, hits, prompt)).message.content or ""
    ans, refused, cited = parse_response(reply, hits, detailed)
    return Result(answer=ans, refused=refused, citations=cited, hits=hits,
                  latency_s=time.perf_counter() - t, raw=reply)


def answer(
    question: str,
    size: str = DEFAULT_SIZE,
    index: str = DEFAULT_INDEX,
    threshold: float = SIM_THRESHOLD,
    k: int = TOP_K,
    detailed: bool = False,
) -> Result:
    """System C: retrieve, apply the similarity threshold, then ask the LLM."""
    t = time.perf_counter()
    from wikirag.retrieval import retrieve
    hits = retrieve(question, k=k, size=size, index=index)
    if not hits or hits[0].score < threshold:
        # Nothing in Wikipedia matches well enough: refuse without calling the LLM.
        return Result(answer="", refused=True, hits=hits, latency_s=time.perf_counter() - t,
                      raw="(refused by similarity threshold)")
    result = answer_from_hits(question, hits, detailed)
    result.latency_s = time.perf_counter() - t
    return result
