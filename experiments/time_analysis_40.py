
import csv
import json
import hashlib
import time
from collections import Counter
from pathlib import Path

import joblib
import numpy as np

from sentence_transformers import SentenceTransformer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

import sys

# Головна папка репозиторію
BASE = Path(__file__).resolve().parent.parent

# Підключення програмного коду методів
sys.path.insert(0, str(BASE / "src"))

from rule_based_tune import (
    PATTERNS,
    calculate_fragment_score,
)


# ==========================================
# 1. ШЛЯХИ ДО ПОЧАТКОВИХ ФАЙЛІВ
# ==========================================

FRAGMENTS = BASE / "data" / "fragmenty_60_token_safe.csv"
LABELS = BASE / "data" / "rozmitka_60_dlia_eksperymentu.csv"

RULE_CONFIG = BASE / "configs" / "rule_based_safe_frozen_config.json"
AI_CONFIG = BASE / "configs" / "ai_semantic_frozen_config.json"
AI_MODEL = BASE / "models" / "ai_semantic_model.joblib"

# Нові файли результатів.
# Початкові результати дослідження не перезаписуємо.
OUTPUT_DIR = BASE / "reruns" / "time_analysis_40"

PREDICTIONS_OUT = OUTPUT_DIR / "time_analysis_40_predictions.csv"
METRICS_OUT = OUTPUT_DIR / "time_analysis_40_metrics.csv"
TIMING_OUT = OUTPUT_DIR / "time_analysis_40_stages.csv"
REPORT_OUT = OUTPUT_DIR / "time_analysis_40_report.txt"

BATCH_SIZE = 32


# ==========================================
# 2. ДОПОМІЖНІ ФУНКЦІЇ
# ==========================================

def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def read_csv(path):
    with path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        return list(csv.DictReader(file))


def read_json(path):
    with path.open(
        "r",
        encoding="utf-8"
    ) as file:
        return json.load(file)


def calculate_metrics(
    method,
    group,
    actual,
    predictions,
    seconds
):
    matrix = confusion_matrix(
        actual,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = matrix.ravel()

    return {
        "method": method,
        "group": group,
        "documents": len(actual),
        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "accuracy": round(
            accuracy_score(actual, predictions), 4
        ),
        "precision": round(
            precision_score(
                actual, predictions, zero_division=0
            ), 4
        ),
        "recall": round(
            recall_score(
                actual, predictions, zero_division=0
            ), 4
        ),
        "f1": round(
            f1_score(
                actual, predictions, zero_division=0
            ), 4
        ),
        "inference_seconds_total": (
            round(seconds, 4)
            if seconds is not None else ""
        ),
    }


def write_csv(path, rows):
    with path.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys())
        )
        writer.writeheader()
        writer.writerows(rows)


# ==========================================
# 3. ОСНОВНА ПРОГРАМА
# ==========================================

def main():

    required = [
        FRAGMENTS,
        LABELS,
        RULE_CONFIG,
        AI_CONFIG,
        AI_MODEL,
    ]

    for path in required:
        if not path.is_file():
            raise SystemExit(
                f"Не знайдено файл: {path.name}"
            )

    # Створюємо папку лише під час запуску програми.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Захист попередніх результатів.
    for path in [
        PREDICTIONS_OUT,
        METRICS_OUT,
        TIMING_OUT,
        REPORT_OUT,
    ]:
        if path.exists():
            raise SystemExit(
                f"Файл {path.name} уже існує. "
                "Перезапис заборонено."
            )

    rule_config = read_json(RULE_CONFIG)
    ai_config = read_json(AI_CONFIG)

    fragment_hash = sha256(FRAGMENTS)
    labels_hash = sha256(LABELS)

    # Перевіряємо зафіксовані параметри.
    for name, config in [
        ("Rule-based", rule_config),
        ("AI", ai_config),
    ]:
        if config["fragments_sha256"] != fragment_hash:
            raise SystemExit(
                f"Не збігається SHA256 фрагментів: {name}"
            )

        if config["labels_sha256"] != labels_hash:
            raise SystemExit(
                f"Не збігається SHA256 міток: {name}"
            )

    if PATTERNS != rule_config["patterns"]:
        raise SystemExit(
            "Правила Rule-based змінилися."
        )

    if sha256(AI_MODEL) != ai_config["classifier_sha256"]:
        raise SystemExit(
            "Навчений AI-класифікатор змінився."
        )

    threshold_rule = int(
        rule_config["threshold"]
    )

    threshold_ai = float(
        ai_config["classification_threshold"]
    )

    print()
    print("АНАЛІЗ ЧАСУ ОБРОБКИ — 40 ДОКУМЕНТІВ")
    print("=" * 50)

    print("Поріг Rule-based:", threshold_rule)
    print("Параметр C ШІ:", ai_config["chosen_C"])
    print("Поріг ШІ:", threshold_ai)

    # ======================================
    # 4. ЗАВАНТАЖЕННЯ ТЕСТОВИХ ДАНИХ
    # ======================================

    label_rows = read_csv(LABELS)

    if len(label_rows) != 60:
        raise SystemExit(
            "Очікується 60 документів у таблиці міток."
        )

    split_counts = Counter()
    test_data = {}
    all_ids = set()

    for row in label_rows:
        idx = int(row["id"])

        if idx in all_ids:
            raise SystemExit(
                f"Повторний ID: {idx}"
            )

        all_ids.add(idx)

        split = row["split_final"].strip()
        split_counts[split] += 1

        if split != "test":
            continue

        label = int(row["verified_label"])

        if label not in (0, 1):
            raise SystemExit(
                f"Недопустима мітка: {idx}"
            )

        test_data[idx] = {
            "actual": label,
            "language": row["language"].strip().lower(),
        }

    if all_ids != set(range(1, 61)):
        raise SystemExit(
            "Неправильний набір 60 ID."
        )

    if split_counts != Counter({
        "tune": 20,
        "test": 40
    }):
        raise SystemExit(
            "Порушено розподіл 20/40."
        )

    if len(test_data) != 40:
        raise SystemExit(
            "Потрібно рівно 40 тестових документів."
        )

    test_fragments = []
    fragment_ids = []
    fragment_counts = Counter()
    seen_fragments = set()

    with FRAGMENTS.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:
            idx = int(row["id"])

            if idx not in test_data:
                continue

            fragment_id = int(row["fragment_id"])
            key = (idx, fragment_id)

            if key in seen_fragments:
                raise SystemExit(
                    f"Повторний фрагмент: {key}"
                )

            seen_fragments.add(key)

            if int(row["token_count"]) > 120:
                raise SystemExit(
                    f"Фрагмент перевищує 120 токенів: {key}"
                )

            text = row["fragment_text"].strip()

            if not text:
                raise SystemExit(
                    f"Порожній фрагмент: {key}"
                )

            test_fragments.append(text)
            fragment_ids.append(idx)
            fragment_counts[idx] += 1

    if any(
        fragment_counts[idx] == 0
        for idx in test_data
    ):
        raise SystemExit(
            "Не всі тестові документи мають фрагменти."
        )

    ids = sorted(test_data)

    print()
    print("Тестових документів:", len(ids))
    print("Тестових фрагментів:", len(test_fragments))

    # ======================================
    # 5. МЕТОД RULE-BASED
    # ======================================

    print()
    print("1. Вимірювання Rule-based...")

    rule_start = time.perf_counter()

    rule_scores = {
        idx: 0 for idx in ids
    }

    for idx, text in zip(
        fragment_ids,
        test_fragments
    ):
        score = calculate_fragment_score(text)

        if score > rule_scores[idx]:
            rule_scores[idx] = score

    rule_predictions = {
        idx: int(rule_scores[idx] >= threshold_rule)
        for idx in ids
    }

    rule_seconds = (
        time.perf_counter() - rule_start
    )

    print(
        f"Час Rule-based: {rule_seconds:.4f} с"
    )

    # ======================================
    # 6. ЗАВАНТАЖЕННЯ МОДЕЛІ ШІ
    # ======================================

    print()
    print("2. Завантаження моделі ШІ...")

    loading_start = time.perf_counter()

    model = SentenceTransformer(
        ai_config["model_name"],
        device="cpu"
    )

    classifier = joblib.load(AI_MODEL)

    loading_seconds = (
        time.perf_counter() - loading_start
    )

    if int(model.max_seq_length) < 120:
        raise SystemExit(
            "Ліміт токенів моделі змінився."
        )

    if classifier.n_features_in_ != (
        model.get_sentence_embedding_dimension()
    ):
        raise SystemExit(
            "Розмірність векторів і класифікатора не збігається."
        )

    print(
        f"Завантаження моделі: {loading_seconds:.4f} с"
    )

    # ======================================
    # 7. ДЕТАЛЬНИЙ АНАЛІЗ ЧАСУ ШІ
    # ======================================

    print()
    print("3. Детальне вимірювання ШІ...")

    # Лічильники часу окремих операцій.
    embedding_seconds = 0.0
    aggregation_seconds = 0.0
    classification_seconds = 0.0

    ai_start = time.perf_counter()

    vector_sums = {}
    vector_counts = Counter()

    # ======================================
    # 7.1. ГЕНЕРАЦІЯ EMBEDDINGS
    # ======================================

    for start in range(
        0,
        len(test_fragments),
        BATCH_SIZE
    ):

        batch_texts = test_fragments[
            start:start + BATCH_SIZE
        ]

        batch_ids = fragment_ids[
            start:start + BATCH_SIZE
        ]

        # Початок вимірювання embeddings.
        embedding_start = time.perf_counter()

        vectors = model.encode(
            batch_texts,
            batch_size=BATCH_SIZE,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        # Накопичуємо час генерації.
        embedding_seconds += (
            time.perf_counter() - embedding_start
        )

        # ==================================
        # 7.2. НАКОПИЧЕННЯ ВЕКТОРІВ
        # ==================================

        aggregation_start = time.perf_counter()

        for idx, vector in zip(
            batch_ids,
            vectors
        ):
            if idx not in vector_sums:
                vector_sums[idx] = np.zeros(
                    len(vector),
                    dtype=np.float64
                )

            vector_sums[idx] += vector
            vector_counts[idx] += 1

        aggregation_seconds += (
            time.perf_counter() - aggregation_start
        )

        processed = min(
            start + BATCH_SIZE,
            len(test_fragments)
        )

        if (
            processed % 512 == 0
            or processed == len(test_fragments)
        ):
            print(
                "Оброблено фрагментів:",
                processed,
                "/",
                len(test_fragments)
            )

    # ======================================
    # 7.3. ФОРМУВАННЯ ВЕКТОРІВ ДОКУМЕНТІВ
    # ======================================

    aggregation_start = time.perf_counter()

    document_vectors = []

    for idx in ids:

        mean = (
            vector_sums[idx] / vector_counts[idx]
        )

        norm = np.linalg.norm(mean)

        if norm == 0:
            raise SystemExit(
                f"Нульовий вектор ID {idx}"
            )

        document_vectors.append(mean / norm)

    X_test = np.asarray(
        document_vectors,
        dtype=np.float64
    )

    aggregation_seconds += (
        time.perf_counter() - aggregation_start
    )

    # ======================================
    # 7.4. LOGISTIC REGRESSION
    # ======================================

    classification_start = time.perf_counter()

    probabilities = classifier.predict_proba(
        X_test
    )[:, 1]

    ai_predictions = {
        idx: int(prob >= threshold_ai)
        for idx, prob in zip(ids, probabilities)
    }

    classification_seconds = (
        time.perf_counter() - classification_start
    )

    # Загальний час усієї обробки ШІ.
    ai_seconds = (
        time.perf_counter() - ai_start
    )

    # Час інших службових операцій.
    overhead_seconds = max(
        0.0,
        ai_seconds
        - embedding_seconds
        - aggregation_seconds
        - classification_seconds
    )

    ai_full_seconds = (
        loading_seconds + ai_seconds
    )

    # ======================================
    # 8. ВИВЕДЕННЯ ЧАСОВИХ ПОКАЗНИКІВ
    # ======================================

    print()
    print("=" * 50)
    print("РЕЗУЛЬТАТИ АНАЛІЗУ ЧАСУ")
    print("=" * 50)

    print(f"Rule-based: {rule_seconds:.4f} с")
    print(f"Завантаження ШІ: {loading_seconds:.4f} с")

    print(
        f"Генерація embeddings: "
        f"{embedding_seconds:.4f} с"
    )

    print(
        f"Об'єднання векторів: "
        f"{aggregation_seconds:.4f} с"
    )

    print(
        f"Logistic Regression: "
        f"{classification_seconds:.4f} с"
    )

    print(
        f"Інші операції: "
        f"{overhead_seconds:.4f} с"
    )

    print(
        f"Загальна обробка ШІ: "
        f"{ai_seconds:.4f} с"
    )

    print(
        f"ШІ із завантаженням: "
        f"{ai_full_seconds:.4f} с"
    )

    print()
    print(
        f"ШІ повільніший за Rule-based: "
        f"{ai_seconds / rule_seconds:.2f} раза"
    )

    # Частка часу кожного етапу.
    embedding_percent = (
        100 * embedding_seconds / ai_seconds
    )

    aggregation_percent = (
        100 * aggregation_seconds / ai_seconds
    )

    classification_percent = (
        100 * classification_seconds / ai_seconds
    )

    print()
    print("ЧАСТКА ЧАСУ ВСЕРЕДИНІ ШІ")
    print(
        f"Embeddings: {embedding_percent:.2f}%"
    )
    print(
        f"Об'єднання: {aggregation_percent:.2f}%"
    )
    print(
        f"Класифікація: {classification_percent:.2f}%"
    )

    # ======================================
    # 9. ПЕРЕВІРКА ЯКОСТІ КЛАСИФІКАЦІЇ
    # ======================================

    # Мітки використовуємо лише після прогнозування.

    actual = [
        test_data[idx]["actual"]
        for idx in ids
    ]

    predicted_rule = [
        rule_predictions[idx]
        for idx in ids
    ]

    predicted_ai = [
        ai_predictions[idx]
        for idx in ids
    ]

    results = [
        calculate_metrics(
            "Rule-based",
            "all",
            actual,
            predicted_rule,
            rule_seconds
        ),
        calculate_metrics(
            "Sentence Embeddings",
            "all",
            actual,
            predicted_ai,
            ai_seconds
        ),
    ]

    # Аналіз якості окремо за мовами.
    for language in ["uk", "en"]:

        positions = [
            pos
            for pos, idx in enumerate(ids)
            if test_data[idx]["language"] == language
        ]

        if not positions:
            continue

        group_actual = [
            actual[pos] for pos in positions
        ]

        for method, predictions in [
            ("Rule-based", predicted_rule),
            ("Sentence Embeddings", predicted_ai),
        ]:

            group_predicted = [
                predictions[pos]
                for pos in positions
            ]

            results.append(
                calculate_metrics(
                    method,
                    language,
                    group_actual,
                    group_predicted,
                    None
                )
            )

    # ======================================
    # 10. ТАБЛИЦЯ ПРОГНОЗІВ
    # ======================================

    prediction_rows = []

    for position, idx in enumerate(ids):

        prediction_rows.append({
            "id": idx,
            "split": "test",
            "language": test_data[idx]["language"],
            "actual_label": actual[position],
            "rule_score": rule_scores[idx],
            "rule_predicted": rule_predictions[idx],
            "ai_probability": round(
                float(probabilities[position]), 6
            ),
            "ai_predicted": ai_predictions[idx],
            "rule_correct": int(
                rule_predictions[idx] == actual[position]
            ),
            "ai_correct": int(
                ai_predictions[idx] == actual[position]
            ),
        })

    # ======================================
    # 11. ТАБЛИЦЯ ЧАСОВИХ ХАРАКТЕРИСТИК
    # ======================================

    timing_rows = [
        {
            "stage": "Rule-based inference",
            "seconds": round(rule_seconds, 6),
        },
        {
            "stage": "AI model loading",
            "seconds": round(loading_seconds, 6),
        },
        {
            "stage": "AI embeddings",
            "seconds": round(embedding_seconds, 6),
        },
        {
            "stage": "AI vector aggregation",
            "seconds": round(aggregation_seconds, 6),
        },
        {
            "stage": "AI Logistic Regression",
            "seconds": round(classification_seconds, 6),
        },
        {
            "stage": "AI other operations",
            "seconds": round(overhead_seconds, 6),
        },
        {
            "stage": "AI inference total",
            "seconds": round(ai_seconds, 6),
        },
        {
            "stage": "AI loading plus inference",
            "seconds": round(ai_full_seconds, 6),
        },
    ]

    # ======================================
    # 12. ЗБЕРЕЖЕННЯ НОВИХ РЕЗУЛЬТАТІВ
    # ======================================

    write_csv(PREDICTIONS_OUT, prediction_rows)
    write_csv(METRICS_OUT, results)
    write_csv(TIMING_OUT, timing_rows)

    report_lines = [
        "АНАЛІЗ ЧАСУ ОБРОБКИ — 40 ДОКУМЕНТІВ",
        "=" * 50,
        f"Rule-based threshold: {threshold_rule}",
        f"AI C: {ai_config['chosen_C']}",
        f"AI threshold: {threshold_ai}",
        f"Batch size: {BATCH_SIZE}",
        f"Documents: {len(ids)}",
        f"Fragments: {len(test_fragments)}",
        "",
        "ЧАСОВІ ПОКАЗНИКИ",
        "=" * 50,
    ]

    for row in timing_rows:
        report_lines.append(
            f"{row['stage']}: {row['seconds']:.6f} sec"
        )

    report_lines += [
        "",
        "ЧАСТКА ЧАСУ ОБРОБКИ ШІ",
        f"Embeddings: {embedding_percent:.2f}%",
        f"Vector aggregation: {aggregation_percent:.2f}%",
        f"Classification: {classification_percent:.2f}%",
        "",
        "ПОРІВНЯННЯ МЕТОДІВ",
        f"AI / Rule-based: {ai_seconds / rule_seconds:.2f}",
        "",
        "РЕЗУЛЬТАТИ КЛАСИФІКАЦІЇ",
    ]

    for result in results:

        report_lines.extend([
            "",
            f"{result['method']} | {result['group']}",
            f"N: {result['documents']}",
            f"Precision: {result['precision']}",
            f"Recall: {result['recall']}",
            f"F1: {result['f1']}",
            f"Accuracy: {result['accuracy']}",
            (
                f"TP={result['TP']} "
                f"FP={result['FP']} "
                f"FN={result['FN']} "
                f"TN={result['TN']}"
            ),
        ])

    report_lines += [
        "",
        "SHA256 фрагментів:",
        fragment_hash,
        "",
        "SHA256 міток:",
        labels_hash,
        "",
        "Правила й параметри не перенавчалися.",
        "Тестові мітки використані тільки для оцінювання.",
        "Розмітка — авторська перевірка за джерелами.",
        "Незалежної експертної перевірки немає.",
        "Вимірювання виконано за один запуск.",
        "Час окремих етапів має накладні витрати.",
    ]

    REPORT_OUT.write_text(
        "\n".join(report_lines),
        encoding="utf-8"
    )

    print()
    print("=" * 50)
    print("АНАЛІЗ ЧАСУ ЗАВЕРШЕНО")
    print("=" * 50)

    for result in results[:2]:
        print()
        print(result["method"])
        print("Precision:", result["precision"])
        print("Recall:", result["recall"])
        print("F1-score:", result["f1"])
        print("Accuracy:", result["accuracy"])

    print()
    print("Створено нові файли:")
    print(PREDICTIONS_OUT.name)
    print(METRICS_OUT.name)
    print(TIMING_OUT.name)
    print(REPORT_OUT.name)

    print()
    print(
        "Зафіксовані моделі та початкові файли "
        "не змінено."
    )


if __name__ == "__main__":
    main()
