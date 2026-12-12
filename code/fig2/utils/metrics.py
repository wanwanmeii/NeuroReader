"""Window-level metric helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class Metrics:
    loss: float
    accuracy: float
    precision: float
    recall: float
    f1: float
    positive_rate: float
    predicted_positive_rate: float
    tp: int
    fp: int
    tn: int
    fn: int


def metrics_from_counts(
    total_loss: float,
    total_windows: int,
    tp: int,
    fp: int,
    tn: int,
    fn: int,
) -> Metrics:
    total = max(tp + tn + fp + fn, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    return Metrics(
        loss=total_loss / max(total_windows, 1),
        accuracy=(tp + tn) / total,
        precision=precision,
        recall=recall,
        f1=f1,
        positive_rate=(tp + fn) / total,
        predicted_positive_rate=(tp + fp) / total,
        tp=int(tp),
        fp=int(fp),
        tn=int(tn),
        fn=int(fn),
    )


def prefix_metrics(prefix: str, metrics: Metrics) -> dict[str, float]:
    return {f"{prefix}_{key}": value for key, value in asdict(metrics).items()}
