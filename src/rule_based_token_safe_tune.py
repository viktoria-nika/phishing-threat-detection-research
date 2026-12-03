
import csv
import json
import hashlib
from collections import Counter
from pathlib import Path

# Використовуємо ті самі правила, що й раніше.
# Логіку rule_based_tune.py не змінюємо.
from rule_based_tune import (
    PATTERNS,
    calculate_fragment_score,
    evaluate,
)


# Головна папка репозиторію
BASE = Path(__file__).resolve().parent.parent

# Підготовлені дані
FRAGMENTS = BASE / "data" / "fragmenty_60_token_safe.csv"
LABELS = BASE / "data" / "rozmitka_60_dlia_eksperymentu.csv"

# Конфігурація попереднього налаштування Rule-based
OLD_CONFIG = BASE / "configs" / "rule_based_frozen_config.json"

# Файл аудиту підготовлених фрагментів
TOKEN_REPORT = BASE / "data" / "audit_token_safe_60.txt"

# Окрема папка для результатів повторного налаштування
OUTPUT_DIR = BASE / "reruns" / "rule_based_token_safe_tune"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RESULTS = OUTPUT_DIR / "rule_based_safe_tune_results.csv"
PREDICTIONS = OUTPUT_DIR / "rule_based_safe_tune_predictions.csv"
CONFIG = OUTPUT_DIR / "rule_based_safe_frozen_config.json"


def file_hash(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def main():

    required_files = [
        FRAGMENTS,
        LABELS,
        OLD_CONFIG,
        TOKEN_REPORT,
    ]

    for path in required_files:
        if not path.is_file():
            raise SystemExit(
                f"Не знайдено файл: {path.name}"
            )

    for path in (RESULTS, PREDICTIONS, CONFIG):
        if path.exists():
            raise SystemExit(
                f"Файл {path.name} вже існує. "
                "Перезапис заборонено."
            )

    # Перевірка незмінності старих правил.
    with OLD_CONFIG.open(
        "r",
        encoding="utf-8"
    ) as file:
        old_config = json.load(file)

    if PATTERNS != old_config["patterns"]:
        raise SystemExit(
            "ПОМИЛКА: правила змінилися "
            "після попереднього налаштування."
        )

    if file_hash(LABELS) != old_config["labels_sha256"]:
        raise SystemExit(
            "ПОМИЛКА: таблиця міток змінилася."
        )

    # Контроль нових фрагментів.
    report_text = TOKEN_REPORT.read_text(
        encoding="utf-8-sig"
    )

    if file_hash(FRAGMENTS) not in report_text:
        raise SystemExit(
            "ПОМИЛКА: контрольна сума нових "
            "фрагментів не збігається зі звітом."
        )

    # Читаємо мітки.
    with LABELS.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        label_rows = list(csv.DictReader(file))

    if len(label_rows) != 60:
        raise SystemExit(
            "ПОМИЛКА: потрібно 60 документів."
        )

    tune_labels = {}
    all_ids = set()
    split_counts = Counter()

    for row in label_rows:
        idx = int(row["id"])

        if idx in all_ids:
            raise SystemExit(
                f"Повторний ID: {idx}"
            )

        all_ids.add(idx)

        split = row["split_final"].strip()
        split_counts[split] += 1

        if split == "tune":
            label = int(row["verified_label"])

            if label not in (0, 1):
                raise SystemExit(
                    f"Некоректна мітка ID {idx}"
                )

            tune_labels[idx] = label

    if all_ids != set(range(1, 61)):
        raise SystemExit(
            "Некоректний набір документів."
        )

    if split_counts != Counter({
        "tune": 20,
        "test": 40
    }):
        raise SystemExit(
            "Порушено розподіл 20/40."
        )

    # Оцінювання лише 20 tune-документів.
    scores = {
        idx: 0 for idx in tune_labels
    }

    evidence = {
        idx: "" for idx in tune_labels
    }

    counts = Counter()

    with FRAGMENTS.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:
            idx = int(row["id"])

            # Тестові документи пропускаємо.
            if idx not in tune_labels:
                continue

            text = row["fragment_text"]
            counts[idx] += 1

            # Використовуємо стару функцію
            # без будь-яких змін.
            score = calculate_fragment_score(text)

            if score > scores[idx]:
                scores[idx] = score
                evidence[idx] = text

    if any(counts[idx] == 0 for idx in tune_labels):
        raise SystemExit(
            "Не всі 20 документів мають фрагменти."
        )

    # Підбір порога лише на tune.
    threshold_rows = []

    for threshold in range(1, 11):

        predictions = {
            idx: int(score >= threshold)
            for idx, score in scores.items()
        }

        metrics = evaluate(
            predictions,
            tune_labels
        )

        threshold_rows.append({
            "threshold": threshold,
            **metrics
        })

    # Той самий принцип вибору,
    # що й у попередньому скрипті.
    best = max(
        threshold_rows,
        key=lambda row: (
            row["f1"],
            -row["FP"],
            row["threshold"]
        )
    )

    chosen_threshold = best["threshold"]

    # Запис результатів порогів.
    with RESULTS.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(threshold_rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(threshold_rows)

    # Прогнози лише tune.
    rows = []

    for idx in sorted(tune_labels):
        rows.append({
            "id": idx,
            "split": "tune",
            "actual_label": tune_labels[idx],
            "rule_score": scores[idx],
            "threshold": chosen_threshold,
            "predicted_label": int(
                scores[idx] >= chosen_threshold
            ),
            "evidence_fragment": evidence[idx]
        })

    with PREDICTIONS.open(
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

    frozen_config = {
        "method": "rule_based",
        "version": "token_safe_v2",
        "threshold": chosen_threshold,
        "selection_metric": "F1_on_tune_only",
        "tune_documents": 20,
        "test_documents_not_evaluated": 40,
        "threshold_metrics": best,
        "fragments_sha256": file_hash(FRAGMENTS),
        "labels_sha256": file_hash(LABELS),
        "patterns": PATTERNS,
    }

    CONFIG.write_text(
        json.dumps(
            frozen_config,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print()
    print("RULE-BASED TOKEN SAFE: ГОТОВО")
    print("=" * 45)

    print("Документів tune:", len(tune_labels))
    print("Мітки tune:", dict(Counter(
        tune_labels.values()
    )))

    print("Обраний поріг:", chosen_threshold)

    print("Precision:", best["precision"])
    print("Recall:", best["recall"])
    print("F1-score:", best["f1"])

    print("TP:", best["TP"])
    print("FP:", best["FP"])
    print("FN:", best["FN"])
    print("TN:", best["TN"])

    print()
    print("Створено:")
    print(RESULTS.name)
    print(PREDICTIONS.name)
    print(CONFIG.name)

    print()
    print(
        "40 тестових документів НЕ оцінювалися."
    )
    print(
        "Початкові файли не змінено."
    )


if __name__ == "__main__":
    main()
