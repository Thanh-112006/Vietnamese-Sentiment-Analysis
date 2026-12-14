from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numpy.typing import NDArray

import joblib
from sklearn.exceptions import NotFittedError
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline

from sentiment.models.base import BaseSentimentModel


class TfidfLogisticRegression(BaseSentimentModel):
    """Mô hình TF-IDF kết hợp Logistic Regression."""

    _LABELS = (0, 1, 2)
    _CHECKPOINT_FILE = "pipeline.joblib"

    def __init__(
        self,
        *,
        seed: int = 42,
        lowercase: bool = False,
        token_pattern: str = r"(?u)\b\w+\b",
        ngram_range: Sequence[int] = (1, 2),
        min_df: int | float = 1,
        C: float = 1.0,
        max_iter: int = 1000,
    ) -> None:
        self.seed = seed
        self.vectorizer_params = {
            "lowercase": lowercase,
            "token_pattern": token_pattern,
            "ngram_range": tuple(ngram_range),
            "min_df": min_df,
        }
        self.classifier_params = {"C": C, "max_iter": max_iter}
        self.pipeline: Pipeline | None = None
        self.dev_metrics_: dict[str, float | list[list[int]]] | None = None

    def fit(
        self,
        texts: Sequence[str],
        labels: Sequence[int],
        *,
        dev_texts: Sequence[str] | None = None,
        dev_labels: Sequence[int] | None = None,
    ) -> None:
        """Huấn luyện trên tập train với tập dev tùy chọn để đánh giá.
        Truyền dev_texts và dev_labels cùng nhau hoặc để cả hai là None."""

        tfidf = TfidfVectorizer(**self.vectorizer_params)
        lr = LogisticRegression(random_state=self.seed, **self.classifier_params)
        pipeline = Pipeline([("tfidf", tfidf), ("lr", lr)])
        pipeline.fit(texts, labels)

        dev_metrics = None
        if dev_texts is not None and dev_labels is not None:
            if not set(dev_labels).issubset(self._LABELS):
                raise ValueError("Nhãn dev phải thuộc tập {0, 1, 2}.")
            predicted = pipeline.predict(dev_texts)
            dev_metrics = {
                "macro_f1": float(f1_score(
                    dev_labels, predicted, labels=self._LABELS, average="macro", zero_division=0
                )),
                "accuracy": float(accuracy_score(dev_labels, predicted)),
                "confusion_matrix": confusion_matrix(
                    dev_labels, predicted, labels=self._LABELS
                ).tolist(),
            }
        self.pipeline = pipeline
        self.dev_metrics_ = dev_metrics

    def _fitted_pipeline(self) -> Pipeline:
        if self.pipeline is None:
            raise NotFittedError("Cần fit hoặc load baseline trước khi sử dụng.")
        return self.pipeline

    def predict_proba(self, texts: Sequence[str]) -> NDArray[np.floating]:
        """Trả ma trận (n, 3) với các cột theo ID nhãn 0, 1, 2."""
        pipeline = self._fitted_pipeline()
        if len(texts) == 0:
            return np.empty((0, len(self._LABELS)))
        return pipeline.predict_proba(texts)

    def save(self, path: Path) -> None:
        """Lưu checkpoint của mô hình."""
        pipeline = self._fitted_pipeline()
        directory = Path(path)
        directory.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=directory) as staging:
            temporary_file = Path(staging) / self._CHECKPOINT_FILE
            joblib.dump(pipeline, temporary_file, compress=3)
            temporary_file.replace(directory / self._CHECKPOINT_FILE)

    @classmethod
    def load(cls, path: Path) -> "TfidfLogisticRegression":
        """Khôi phục mô hình từ checkpoint."""
        checkpoint = Path(path) / cls._CHECKPOINT_FILE
        pipeline = joblib.load(checkpoint)
        if not isinstance(pipeline, Pipeline):
            raise ValueError(f"Checkpoint {checkpoint} cần chứa một sklearn Pipeline.")
        classifier = pipeline.named_steps.get("lr")
        classes = tuple(getattr(pipeline, "classes_", ()))
        if not isinstance(classifier, LogisticRegression) or classes != cls._LABELS:
            raise ValueError(f"Checkpoint {checkpoint} cần có Logistic Regression với ba lớp 0, 1, 2.")
        model = cls(seed=classifier.random_state)
        model.pipeline = pipeline
        return model
