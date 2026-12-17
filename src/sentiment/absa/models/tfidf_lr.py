"""TF-IDF dùng chung và một Logistic Regression cho mỗi khía cạnh UIT-ViSFD."""
from collections.abc import Sequence
from pathlib import Path

import joblib
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from sentiment.absa.data import ASPECTS, STATES
from sentiment.absa.predict import validate_probabilities


class TfidfAspectClassifier:
    def __init__(self, *, seed: int = 42, ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                 lowercase=True, C=10.0, class_weight=None, max_iter=1000):
        self.vectorizer = TfidfVectorizer(
            ngram_range=tuple(ngram_range), min_df=min_df, sublinear_tf=sublinear_tf,
            lowercase=lowercase, token_pattern=r"(?u)\b\w+\b",
        )
        self.lr_params = dict(C=C, class_weight=class_weight, max_iter=max_iter, random_state=seed)
        self.classifiers = []

    def fit(self, texts: Sequence[str], targets: np.ndarray) -> None:
        y = np.asarray(targets)
        if (not len(texts) or y.shape != (len(texts), len(ASPECTS))
                or not np.issubdtype(y.dtype, np.integer) or y.min() < 0 or y.max() >= len(STATES)):
            raise ValueError("Nhãn cần có dạng [N, 10] với mã nguyên từ 0 đến 3.")
        self.classifiers.clear()
        features = self.vectorizer.fit_transform(texts)
        # Chạy tuần tự trên ma trận thưa để hạn chế RAM và số luồng BLAS.
        with threadpool_limits(limits=1, user_api="blas"):
            for j, aspect in enumerate(ASPECTS):
                labels = y[:, j]
                if np.unique(labels).size == 1:
                    classifier = DummyClassifier(strategy="most_frequent")
                else:
                    classifier = LogisticRegression(**self.lr_params)
                print(f"[{j+1}/{len(ASPECTS)}] {aspect}: {type(classifier).__name__}", flush=True)
                classifier.fit(features, labels)
                self.classifiers.append(classifier)

    def predict_proba(self, texts: Sequence[str]) -> np.ndarray:
        """Đầu vào đã xử lý theo use_segment, đầu ra theo thứ tự ASPECTS và STATES."""
        if len(self.classifiers) != len(ASPECTS):
            raise RuntimeError("Cần huấn luyện hoặc nạp checkpoint trước khi dự đoán.")
        features = self.vectorizer.transform(texts)
        scores = np.zeros((len(texts), len(ASPECTS), len(STATES)))
        for j, classifier in enumerate(self.classifiers):
            # Nếu thiếu lớp trong train thì sklearn không trả cột xác suất cho lớp đó.
            scores[:, j, classifier.classes_] = classifier.predict_proba(features)
        return validate_probabilities(scores, len(texts))

    def save(self, directory: Path) -> None:
        if len(self.classifiers) != len(ASPECTS):
            raise RuntimeError("Mô hình chưa được huấn luyện đầy đủ.")
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / "pipeline.joblib").open("xb") as stream:
            joblib.dump({"model": self, "aspects": ASPECTS, "states": STATES}, stream, compress=3)

    @classmethod
    def load(cls, directory: Path) -> "TfidfAspectClassifier":
        payload = joblib.load(directory / "pipeline.joblib")
        if (payload["aspects"] != ASPECTS or payload["states"] != STATES
                or not isinstance(payload["model"], cls)):
            raise ValueError("Checkpoint không khớp mô hình hoặc thứ tự nhãn UIT-ViSFD.")
        return payload["model"]
