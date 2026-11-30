"""Text cleaning and word-window chunking, written as Polars expressions so that
Polars runs them in parallel on all CPU cores."""

import polars as pl

from wikirag.config import CHUNK_OVERLAP, CHUNK_WORDS, MIN_ARTICLE_WORDS, MIN_TAIL_WORDS

# Trailing sections that are lists of links/sources, not prose.
_TAIL_SECTIONS = (
    r"(?s)\n\s*(?:References|External links|See also|Further reading|Notes|"
    r"Bibliography|Sources|Citations|Footnotes)\s*\n.*$"
)


def clean_articles(df: pl.DataFrame) -> pl.DataFrame:
    """Input columns: title, text. Drops reference sections, disambiguation pages
    and stubs, and collapses all whitespace to single spaces."""
    return (
        df.with_columns(
            pl.col("text")
            .str.replace(_TAIL_SECTIONS, "")
            .str.replace_all(r"\s+", " ")
            .str.strip_chars()
        )
        .filter(~pl.col("text").str.slice(0, 400).str.contains("may refer to:"))
        .filter(pl.col("text").str.count_matches(" ") + 1 >= MIN_ARTICLE_WORDS)
    )


def chunk_articles(
    df: pl.DataFrame,
    size: int = CHUNK_WORDS,
    overlap: int = CHUNK_OVERLAP,
    min_tail: int = MIN_TAIL_WORDS,
) -> pl.DataFrame:
    """Split each article's (already whitespace-normalised) text into windows of
    `size` words that overlap by `overlap` words.

    A tail with fewer than `min_tail` new words is merged into the previous chunk
    instead of becoming a tiny chunk of its own, so the last chunk of an article
    can have up to size + min_tail words (250 with the defaults).

    Input columns: title, text (+ any others, which are carried along).
    Output: one row per chunk, with `text` replaced by the chunk text and an
    extra `chunk_in_article` column (0, 1, 2, ...).

    Memory is linear in the number of words: every word becomes one row (two rows
    if it lies in the overlap of two chunks), and the chunks are joined back with a
    group-by. Slicing a per-article word list once per chunk instead would copy the
    whole list for every chunk, which is quadratic and runs out of memory on long
    articles.

    Chunk k covers words [k*stride, k*stride + size); the last chunk L instead
    runs to the end of the article.
    """
    stride = size - overlap
    n = pl.col("_words").list.len()
    # Index of the last chunk: the last start that still leaves >= min_tail new words.
    n_eff = pl.max_horizontal(n - overlap - min_tail, pl.lit(1))
    last_chunk = (n_eff - 1) // stride

    df = df.with_row_index("_aid")
    words = (
        df.select(
            "_aid",
            _words=pl.col("text").str.split(" "),
        )
        .with_columns(_last=last_chunk, _pos=pl.int_ranges(0, n))
        .explode("_words", "_pos")
        .with_columns(_k=pl.col("_pos") // stride)
    )
    # Every word belongs to chunk min(k, L) ...
    primary = words.select("_aid", "_pos", "_words", _c=pl.min_horizontal("_k", "_last"))
    # ... and, if it is in the first `overlap` words of its block, also to chunk k-1.
    # (When k > L, chunk k-1 is clipped to L as well, so it is already covered.)
    secondary = words.filter(
        (pl.col("_pos") % stride < overlap) & (pl.col("_k") >= 1) & (pl.col("_k") <= pl.col("_last"))
    ).select("_aid", "_pos", "_words", _c=pl.col("_k") - 1)

    chunks = (
        pl.concat([primary, secondary])
        .sort("_aid", "_c", "_pos")
        .group_by("_aid", "_c", maintain_order=True)
        .agg(text=pl.col("_words").str.join(" "))
    )
    return (
        chunks.join(df.drop("text"), on="_aid", how="left", maintain_order="left")
        .rename({"_c": "chunk_in_article"})
        .with_columns(pl.col("chunk_in_article").cast(pl.Int32))
        .drop("_aid")
    )
