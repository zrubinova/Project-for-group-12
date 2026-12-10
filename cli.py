"""Ask Wikipedia questions from the terminal (the mock deployment).

    uv run cli.py "When did the Normans conquer England?"
    uv run cli.py                          # interactive: type questions, empty line to quit
    uv run cli.py --size 100k --index ivf "..."
    uv run cli.py --show-passages "..."    # also print the retrieved passages
    uv run cli.py --detailed "..."         # longer, more detailed answer (3-6 sentences)

Needs Ollama running with phi3:mini (see WORK_PLAN.md).
"""

import os
import sys

if sys.platform == "darwin":
    # Without this the program can crash silently on a Mac (exit code 139) while searching.
    os.environ.setdefault("OMP_NUM_THREADS", "1")

import wikirag  # noqa: F401  (before faiss/torch load: sets the OpenMP fix)

import argparse
import sys
import textwrap

from wikirag.config import DEFAULT_INDEX, DEFAULT_SIZE, SIM_THRESHOLD, SIZES
from wikirag.rag import REFUSAL, answer


def show(question: str, args: argparse.Namespace) -> None:
    try:
        r = answer(question, size=args.size, index=args.index, threshold=args.threshold,
                   detailed=args.detailed)
    except Exception as e:  # most often: Ollama is not running
        print(f"Error: {e}\nIs Ollama running? Try: ollama run phi3:mini \"hi\"", file=sys.stderr)
        return

    print()
    if r.refused:
        print(f"Answer: {REFUSAL}")
    elif args.detailed:
        print("Answer:")
        print(textwrap.indent(textwrap.fill(r.answer, 100, replace_whitespace=False), "  "))
    else:
        print(f"Answer: {r.answer}")
    if r.refused and r.hits and r.hits[0].score < args.threshold:
        print("        (no Wikipedia passage matched the question well enough)")
    by_id = {h.chunk_id: h for h in r.hits}
    if r.citations:
        print("\nSources:")
        for title, url in dict.fromkeys((by_id[c].title, by_id[c].url) for c in r.citations):
            print(f"  - {title}: {url}")
    elif r.refused and r.hits:
        print("\nClosest Wikipedia articles, if you want to read further:")
        for title, url in list(dict.fromkeys((h.title, h.url) for h in r.hits))[:3]:
            print(f"  - {title}: {url}")
    if args.show_passages:
        print("\nRetrieved passages:")
        for i, h in enumerate(r.hits, start=1):
            print(f"  [{i}] {h.title} (similarity {h.score:.2f})")
            print(textwrap.indent(textwrap.fill(h.text, 100), "      "))
    print(f"\n({r.latency_s:.1f} s)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Ask questions answered only from Wikipedia.")
    ap.add_argument("question", nargs="*", help="the question (omit for interactive mode)")
    ap.add_argument("--size", choices=list(SIZES), default=DEFAULT_SIZE)
    ap.add_argument("--index", choices=["flat", "ivf"], default=DEFAULT_INDEX)
    ap.add_argument("--threshold", type=float, default=SIM_THRESHOLD)
    ap.add_argument("--show-passages", action="store_true")
    ap.add_argument("--detailed", "-d", action="store_true",
                    help="give a longer, more detailed answer (slower, still grounded in the passages)")
    args = ap.parse_args()

    if args.question:
        show(" ".join(args.question), args)
        return
    print("Wikipedia assistant - answers come only from Wikipedia. Empty line to quit.")
    print("Loading the search index (a few seconds the first time)...")
    while True:
        try:
            q = input("\nQuestion: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            break
        show(q, args)


if __name__ == "__main__":
    main()
