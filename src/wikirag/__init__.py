"""Grounded question answering over Wikipedia with RAG (Big Data, Group 12).

IMPORTANT: `import wikirag` must come before `import faiss` / `import torch` in every
script. On macOS both libraries bundle their own OpenMP runtime, and the process
segfaults unless this variable is set before the first of them is loaded.
"""

import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
