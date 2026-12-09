"""Plot completed evaluation and the existing scaling measurements."""
import argparse
from pathlib import Path
import wikirag  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import polars as pl
from wikirag.config import RESULTS_DIR, SIZES


def make_charts(run_dir: Path):
    figures = run_dir / "figures"
    figures.mkdir(exist_ok=True)
    summary = pl.read_csv(run_dir / "eval_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    x = list(range(summary.height))
    for offset, metric in [(-0.2, "exact_match"), (0.2, "f1")]:
        axes[0].bar([i + offset for i in x], summary[metric], width=0.4, label=metric)
    axes[0].set(xticks=x, xticklabels=summary["system"].to_list(), ylabel="Score (%)", ylim=(0, 100))
    axes[0].legend()
    axes[1].bar(summary["system"].to_list(), summary["latency_p50_s"])
    axes[1].set(ylabel="Median latency (seconds)")
    counts = ", ".join(f"{r['system']}: {r['n']}" for r in summary.to_dicts())
    fig.suptitle(f"Evaluation sample sizes ({counts})")
    fig.tight_layout()
    fig.savefig(figures / "comparison.png", dpi=180)
    plt.close(fig)

    bench = pl.read_csv(RESULTS_DIR / "retrieval_bench.csv")
    fig, ax = plt.subplots(figsize=(7, 4))
    for size in SIZES:
        group = bench.filter((pl.col("size") == size) & (pl.col("index") == "ivf"))
        ax.plot(group["search_ms_p50"], group["recall@5"], "o-", label=size)
        for row in group.to_dicts():
            ax.annotate(str(row["nprobe"]), (row["search_ms_p50"], row["recall@5"]))
    ax.set(xlabel="Median search time (ms)", ylabel="Recall@5", xscale="log",
           title="IVF trade-off (labels: nprobe)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures / "ivf_tradeoff.png", dpi=180)
    plt.close(fig)

    embed = pl.read_csv(RESULTS_DIR / "embed_stats.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, metric, label in zip(axes, ["embed_seconds", "peak_rss_mb"],
                                  ["Embedding time (s)", "Peak process RAM (MiB)"]):
        axis.plot(embed["chunks"], embed[metric], "o-")
        axis.set(xscale="log", yscale="log", xlabel="Chunks", ylabel=label)
    fig.suptitle("Recorded indexing measurements (original hardware)")
    fig.tight_layout()
    fig.savefig(figures / "scaling.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    make_charts(parser.parse_args().run_dir)
