from __future__ import annotations

from pathlib import Path

import pandas as pd


def aggregate_scored_headlines(scored: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    """Aggregate headline probabilities into a daily FinBERT sentiment score."""
    required = {date_col, "positive", "negative", "neutral"}
    missing = required.difference(scored.columns)
    if missing:
        raise ValueError(f"Missing scored headline columns: {', '.join(sorted(missing))}")

    df = scored.copy()
    df[date_col] = pd.to_datetime(df[date_col], utc=True).dt.floor("D")
    for col in ("positive", "negative", "neutral"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=[date_col, "positive", "negative", "neutral"])
    df["sentiment_score"] = (df["positive"] - df["negative"]).clip(-1.0, 1.0)

    out = (
        df.groupby(date_col, as_index=False)
        .agg(sentiment_score=("sentiment_score", "mean"), news_count=("sentiment_score", "size"))
        .rename(columns={date_col: "date"})
        .sort_values("date")
        .reset_index(drop=True)
    )
    return out[["date", "sentiment_score", "news_count"]]


def score_headlines_csv(
    path: str | Path,
    *,
    date_col: str = "date",
    text_col: str = "headline",
    model_name: str = "ProsusAI/finbert",
    batch_size: int = 16,
) -> pd.DataFrame:
    """Score timestamped financial headlines with FinBERT and aggregate by UTC day.

    The Transformers dependency is imported lazily so the core project can run
    without downloading the FinBERT model.
    """
    source = pd.read_csv(path)
    missing = {date_col, text_col}.difference(source.columns)
    if missing:
        raise ValueError(f"Missing headline CSV columns: {', '.join(sorted(missing))}")
    source = source.dropna(subset=[date_col, text_col]).copy()
    if source.empty:
        raise ValueError("Headline CSV contains no usable rows")

    try:
        from transformers import pipeline
    except ImportError as exc:
        raise RuntimeError(
            "FinBERT requires the optional dependencies. Install requirements-finbert.txt first."
        ) from exc

    classifier = pipeline("text-classification", model=model_name)
    texts = source[text_col].astype(str).tolist()
    results = classifier(texts, top_k=None, truncation=True, batch_size=batch_size)

    scored_rows = []
    for raw_date, labels in zip(source[date_col].tolist(), results):
        by_label = {str(item["label"]).lower(): float(item["score"]) for item in labels}
        scored_rows.append(
            {
                "date": raw_date,
                "positive": by_label.get("positive", 0.0),
                "negative": by_label.get("negative", 0.0),
                "neutral": by_label.get("neutral", 0.0),
            }
        )
    return aggregate_scored_headlines(pd.DataFrame(scored_rows))


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Score dated headlines with ProsusAI/finbert")
    parser.add_argument("input_csv")
    parser.add_argument("output_csv")
    parser.add_argument("--date-col", default="date")
    parser.add_argument("--text-col", default="headline")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args(argv)

    daily = score_headlines_csv(
        args.input_csv,
        date_col=args.date_col,
        text_col=args.text_col,
        batch_size=args.batch_size,
    )
    daily.to_csv(args.output_csv, index=False)
    print(f"Saved {len(daily)} daily sentiment rows to {args.output_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
