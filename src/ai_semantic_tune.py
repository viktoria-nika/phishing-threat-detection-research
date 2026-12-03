
import csv
import hashlib
import json
import platform
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneOut


# Головна папка репозиторію
BASE = Path(__file__).resolve().parent.parent

# Підготовлені дані
FRAGMENTS = BASE / "data" / "fragmenty_60_token_safe.csv"
LABELS = BASE / "data" / "rozmitka_60_dlia_eksperymentu.csv"

# Зафіксована конфігурація Rule-based
RULE_CONFIG = BASE / "configs" / "rule_based_safe_frozen_config.json"

# Файл аудиту підготовлених фрагментів
TOKEN_AUDIT = BASE / "data" / "audit_token_safe_60.txt"

# Окрема папка для результатів повторного навчання
OUTPUT_DIR = BASE / "reruns" / "ai_semantic_tune"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

METRICS_OUT = OUTPUT_DIR / "ai_semantic_loo_metrics.csv"
PREDICTIONS_OUT = OUTPUT_DIR / "ai_semantic_loo_predictions.csv"
MODEL_OUT = OUTPUT_DIR / "ai_semantic_model.joblib"
CONFIG_OUT = OUTPUT_DIR / "ai_semantic_frozen_config.json"


MODEL_NAME = (
    "sentence-transformers/"
    "paraphrase-multilingual-MiniLM-L12-v2"
)


BATCH_SIZE = 32
C_VALUES = [0.1, 1.0, 10.0, 100.0]


def sha256_file(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def metrics_from_predictions(actual, predicted):
    tp = tn = fp = fn = 0

    for truth, prediction in zip(actual, predicted):
        if truth == 1 and prediction == 1:
            tp += 1
        elif truth == 0 and prediction == 0:
            tn += 1
        elif truth == 0 and prediction == 1:
            fp += 1
        else:
            fn += 1

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0
    )

    return {
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def create_classifier(c_value):
    return LogisticRegression(
        C=c_value,
        class_weight="balanced",
        solver="liblinear",
        max_iter=1000,
        random_state=42,
    )


def main():

    required = [
        FRAGMENTS,
        LABELS,
        RULE_CONFIG,
        TOKEN_AUDIT,
    ]

    for path in required:
        if not path.exists():
            raise SystemExit(
                f"Не знайдено файл: {path.name}"
            )

    outputs = [
        METRICS_OUT,
        PREDICTIONS_OUT,
        MODEL_OUT,
        CONFIG_OUT,
    ]

    for path in outputs:
        if path.exists():
            raise SystemExit(
                f"Файл {path.name} уже існує. "
                "Перезапис заборонено."
            )

    with RULE_CONFIG.open(
        encoding="utf-8"
    ) as file:
        rule_config = json.load(file)

    # Обидва методи мають використовувати
    # однакові зафіксовані фрагменти.
    if sha256_file(FRAGMENTS) != (
        rule_config["fragments_sha256"]
    ):
        raise SystemExit(
            "ПОМИЛКА: фрагменти не відповідають "
            "зафіксованій Rule-based версії."
        )

    if sha256_file(LABELS) != (
        rule_config["labels_sha256"]
    ):
        raise SystemExit(
            "ПОМИЛКА: розмітка змінилася."
        )

    if sha256_file(FRAGMENTS) not in (
        TOKEN_AUDIT.read_text(encoding="utf-8-sig")
    ):
        raise SystemExit(
            "ПОМИЛКА: аудит фрагментів не збігається."
        )

    # Зчитування метаданих.
    with LABELS.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        label_rows = list(csv.DictReader(file))

    if len(label_rows) != 60:
        raise SystemExit(
            "ПОМИЛКА: очікується 60 документів."
        )

    tune_labels = {}
    all_ids = set()
    splits = Counter()

    for row in label_rows:
        idx = int(row["id"])

        if idx in all_ids:
            raise SystemExit(
                f"Повторний ID: {idx}"
            )

        all_ids.add(idx)
        split = row["split_final"].strip()
        splits[split] += 1

        if split == "tune":
            label = int(row["verified_label"])

            if label not in (0, 1):
                raise SystemExit(
                    f"Неправильна мітка ID {idx}"
                )

            tune_labels[idx] = label

    if all_ids != set(range(1, 61)):
        raise SystemExit(
            "ПОМИЛКА: неправильний набір ID."
        )

    if splits != Counter({
        "tune": 20,
        "test": 40
    }):
        raise SystemExit(
            "ПОМИЛКА: порушено розподіл 20/40."
        )

    if len(tune_labels) != 20:
        raise SystemExit(
            "ПОМИЛКА: немає 20 tune-документів."
        )

    # Читаємо фрагменти лише tune.
    # Тестові тексти НЕ перетворюємо на вектори.
    tune_fragments = []
    fragment_doc_ids = []
    fragment_counts = Counter()
    seen_fragment_ids = set()

    with FRAGMENTS.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        reader = csv.DictReader(file)

        for row in reader:
            idx = int(row["id"])

            if idx not in tune_labels:
                continue

            fragment_id = int(row["fragment_id"])
            key = (idx, fragment_id)

            if key in seen_fragment_ids:
                raise SystemExit(
                    f"Повторний фрагмент: {key}"
                )

            seen_fragment_ids.add(key)

            tokens = int(row["token_count"])

            if tokens > 120:
                raise SystemExit(
                    f"Фрагмент перевищує 120 токенів: {key}"
                )

            text = row["fragment_text"].strip()

            if not text:
                raise SystemExit(
                    f"Порожній фрагмент: {key}"
                )

            tune_fragments.append(text)
            fragment_doc_ids.append(idx)
            fragment_counts[idx] += 1

    if any(
        fragment_counts[idx] == 0
        for idx in tune_labels
    ):
        raise SystemExit(
            "ПОМИЛКА: не всі tune-документи "
            "мають фрагменти."
        )

    print()
    print("Завантаження моделі Sentence Embeddings...")
    print(MODEL_NAME)

    model = SentenceTransformer(MODEL_NAME)

    if int(model.max_seq_length) < 120:
        raise SystemExit(
            "ПОМИЛКА: поточний ліміт моделі "
            "менший за довжину підготовлених фрагментів."
        )

    print()
    print("Документів tune:", len(tune_labels))
    print("Фрагментів tune:", len(tune_fragments))
    print("Обчислення семантичних векторів...")

    vectors = model.encode(
        tune_fragments,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    if len(vectors) != len(fragment_doc_ids):
        raise SystemExit(
            "ПОМИЛКА: кількість векторів не збігається."
        )

    # Формуємо один вектор на документ.
    # Кожен документ матиме однакову вагу
    # в Logistic Regression.
    document_ids = sorted(tune_labels)

    sums = {
        idx: np.zeros(
            vectors.shape[1],
            dtype=np.float64
        )
        for idx in document_ids
    }

    for idx, vector in zip(
        fragment_doc_ids,
        vectors
    ):
        sums[idx] += vector

    document_vectors = []

    for idx in document_ids:
        mean_vector = (
            sums[idx] / fragment_counts[idx]
        )

        norm = np.linalg.norm(mean_vector)

        if norm == 0:
            raise SystemExit(
                f"Нульовий вектор документа ID {idx}"
            )

        document_vectors.append(
            mean_vector / norm
        )

    X = np.asarray(
        document_vectors,
        dtype=np.float64
    )

    y = np.asarray(
        [tune_labels[idx] for idx in document_ids],
        dtype=int
    )

    # Leave-One-Out: кожна публікація
    # перевіряється моделлю, яка НЕ
    # навчалася саме на цій публікації.
    loo = LeaveOneOut()

    results = []
    probabilities_by_c = {}

    print()
    print("Перевірка параметрів Leave-One-Out...")

    for c_value in C_VALUES:

        probabilities = np.zeros(
            len(y),
            dtype=np.float64
        )

        for train_index, validation_index in (
            loo.split(X)
        ):
            classifier = create_classifier(c_value)

            classifier.fit(
                X[train_index],
                y[train_index]
            )

            probabilities[validation_index[0]] = (
                classifier.predict_proba(
                    X[validation_index]
                )[0, 1]
            )

        predicted = (
            probabilities >= 0.5
        ).astype(int)

        metrics = metrics_from_predictions(
            y,
            predicted
        )

        results.append({
            "C": c_value,
            **metrics
        })

        probabilities_by_c[c_value] = probabilities

        print(
            "C =", c_value,
            "| F1 =", metrics["f1"],
            "| FP =", metrics["FP"],
            "| FN =", metrics["FN"]
        )

    # Вибір найкращого C:
    # F1 -> менше FP -> менше C.
    best = max(
        results,
        key=lambda item: (
            item["f1"],
            -item["FP"],
            -item["C"]
        )
    )

    chosen_c = best["C"]

    # Прогнози Leave-One-Out для tune.
    chosen_probabilities = probabilities_by_c[
        chosen_c
    ]

    prediction_rows = []

    for position, idx in enumerate(document_ids):
        probability = float(
            chosen_probabilities[position]
        )

        prediction_rows.append({
            "id": idx,
            "split": "tune",
            "actual_label": int(y[position]),
            "probability_class_1": round(
                probability, 6
            ),
            "predicted_label": int(
                probability >= 0.5
            ),
            "fragments": fragment_counts[idx],
            "validation": "Leave-One-Out"
        })

    # Навчаємо фінальну модель на всіх 20
    # tune-документах для майбутнього тесту.
    final_classifier = create_classifier(
        chosen_c
    )

    final_classifier.fit(X, y)

    # Записуємо результати.
    with METRICS_OUT.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys())
        )
        writer.writeheader()
        writer.writerows(results)

    with PREDICTIONS_OUT.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(prediction_rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(prediction_rows)

    joblib.dump(
        final_classifier,
        MODEL_OUT
    )

    frozen_config = {
        "method": "multilingual_sentence_embeddings_logreg",
        "model_name": MODEL_NAME,
        "classifier": "LogisticRegression",
        "aggregation": "mean_normalized_fragment_embeddings",
        "fragment_embeddings_normalized": True,
        "model_max_seq_length": int(model.max_seq_length),
        "batch_size": BATCH_SIZE,
        "chosen_C": chosen_c,
        "classification_threshold": 0.5,
        "selection": "Leave-One-Out_F1_on_20_tune",
        "tune_documents": 20,
        "test_documents_not_evaluated": 40,
        "loo_metrics": best,
        "fragments_sha256": sha256_file(FRAGMENTS),
        "labels_sha256": sha256_file(LABELS),
        "classifier_sha256": sha256_file(MODEL_OUT),
        "tune_ids": document_ids,
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
    }

    CONFIG_OUT.write_text(
        json.dumps(
            frozen_config,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print()
    print("AI SEMANTIC: НАЛАШТУВАННЯ ЗАВЕРШЕНО")
    print("=" * 45)

    print("Документів tune:", len(document_ids))
    print("Обраний C:", chosen_c)
    print("Precision LOO:", best["precision"])
    print("Recall LOO:", best["recall"])
    print("F1-score LOO:", best["f1"])

    print("TP:", best["TP"])
    print("FP:", best["FP"])
    print("FN:", best["FN"])
    print("TN:", best["TN"])

    print()
    print("Створено:")
    print(METRICS_OUT.name)
    print(PREDICTIONS_OUT.name)
    print(MODEL_OUT.name)
    print(CONFIG_OUT.name)

    print()
    print("40 тестових документів НЕ оцінювалися.")
    print("Початкові файли не змінено.")


if __name__ == "__main__":
    main()
