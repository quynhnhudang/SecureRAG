"""Developer tool for Phase 1: run a filtered retrieval from the command line.

    python -m scripts.search "last day to withdraw" --levels public
    python -m scripts.search "sick leave accrual" --levels public staff

There is no auth here; you must state the access levels explicitly. In Phase 2 the
levels come from the authenticated user's role instead.
"""

from __future__ import annotations

import argparse

from app.config import get_settings
from app.db import make_engine, make_session_factory, session_scope
from app.ingestion.embed import make_embedder
from app.models import AccessLevel
from app.retrieval.search import search


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("query")
    parser.add_argument(
        "--levels", nargs="+", required=True, choices=[lvl.value for lvl in AccessLevel]
    )
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--min-similarity", type=float, default=None)
    args = parser.parse_args()

    settings = get_settings()
    embedder = make_embedder(settings)
    factory = make_session_factory(make_engine(settings.database_url))
    with session_scope(factory) as session:
        results = search(
            session,
            embedder.embed_query(args.query),
            frozenset(AccessLevel(v) for v in args.levels),
            embedder.name,
            args.top_k or settings.retrieval_top_k,
            settings.retrieval_min_similarity
            if args.min_similarity is None
            else args.min_similarity,
        )
    if not results:
        print("No chunks above the similarity threshold.")
    for r in results:
        print(
            f"{r.similarity:.3f}  [{r.access_level}] {r.document_id}#{r.chunk_index}  {r.section}"
        )
        print(
            "      " + r.content[:160].replace("\n", " ") + ("..." if len(r.content) > 160 else "")
        )


if __name__ == "__main__":
    main()
