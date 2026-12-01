"""Reusable RAG / chat evaluation framework.

Pure, deterministic checks first (`metrics`, `checks`), execution second
(`runner`), reporting last (`reporting`). Nothing here imports the FastAPI app,
so the checks can score a live API, a recorded replay file, or a scripted
executor in a unit test identically.

    python scripts/run_rag_eval.py --help
"""
