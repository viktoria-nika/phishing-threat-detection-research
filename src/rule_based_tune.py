
import csv
import json
import hashlib
import re
from collections import Counter
from pathlib import Path


# Головна папка репозиторію
BASE = Path(__file__).resolve().parent.parent

# Початкові фрагменти та розмітка
FRAGMENTS = BASE / "data" / "fragmenty_60_dlia_modeliv.csv"
LABELS = BASE / "data" / "rozmitka_60_dlia_eksperymentu.csv"

# Окрема папка для результатів повторного налаштування
OUTPUT_DIR = BASE / "reruns" / "rule_based_tune"

RESULTS = OUTPUT_DIR / "rule_based_tune_results.csv"
PREDICTIONS = OUTPUT_DIR / "rule_based_tune_predictions.csv"
CONFIG = OUTPUT_DIR / "rule_based_frozen_config.json"

RULE_VERSION = "1.0"

# Правила складено до отримання прогнозів
# на тестових 40 документах.
PATTERNS = {
    "phishing": (
        r"\b(?:phish(?:ing|ed|er|ers)?|"
        r"spear[\s-]?phish\w*|vishing|smishing)\b"
        r"|фішинг\w*|вішинг\w*|смішинг\w*"
    ),
    "deception": (
        r"\b(?:fake|fraudulent|spoof\w*|"
        r"impersonat\w*|masquerad\w*|"
        r"pretend\w*)\b"
        r"|підробл\w*|фальшив\w*|"
        r"нібито|начебто|маскув\w*|"
        r"видаюч\w*\s+себе"
    ),
    "delivery": (
        r"\b(?:email\w*|e-mail\w*|"
        r"attachment\w*|link\w*|"
        r"message\w*|document\w*|"
        r"website\w*|captcha|"
        r"telegram|whatsapp|signal|teams|"
        r"sms|pdf|zip)\b"
        r"|лист\w*|пошт\w*|посилан\w*|"
        r"вкладен\w*|документ\w*|"
        r"архів\w*|повідомлен\w*|"
        r"месенджер\w*|сайт\w*"
    ),
    "harm": (
        r"\b(?:malicious|malware|payload|"
        r"credential\w*|password\w*|"
        r"steal\w*|compromis\w*|"
        r"download\w*|macro\w*|"
        r"infect\w*|redirect\w*)\b"
        r"|шкідлив\w*|парол\w*|"
        r"обліков\w*|викраден\w*|"
        r"завантажен\w*|макрос\w*|"
        r"перенаправлен\w*"
    ),
    "actor": (
        r"\b(?:threat actors?|attackers?|"
        r"adversar\w*|targeted|"
        r"delivered|distributed|"
        r"observed|sent)\b"
        r"|зловмисник\w*|угрупован\w*|"
        r"зафіксован\w*|надіслан\w*|"
        r"розповсюдж\w*|атакуюч\w*"
    ),
    "campaign": (
        r"\b(?:campaign\w*|"
        r"targeting|victims?)\b"
        r"|кампані\w*|цільов\w*|"
        r"жертв\w*"
    ),
    "advice": (
        r"\b(?:recommend\w*|"
        r"mitigation\w*|guidance|"
        r"best practices?|"
        r"train users|do not click)\b"
        r"|рекоменд\w*|порад\w*|"
        r"навчан\w*|інструктаж\w*"
    ),
    "education": (
        r"phishing is a form|"
        r"types of phishing|"
        r"general security|"
        r"what is phishing|"
        r"фішинг\s*[—-]?\s*це|"
        r"види фішингу"
    ),
    "simulation": (
        r"\b(?:simulat\w*|"
        r"red team(?:ing)?|"
        r"authorized exercise|"
        r"phishing assessment)\b"
        r"|імітаці\w*\s+фішинг\w*|"
        r"симуляці\w*\s+фішинг\w*"
    ),
}


COMPILED = {
    name: re.compile(pattern, re.IGNORECASE)
    for name, pattern in PATTERNS.items()
}


def file_hash(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def calculate_fragment_score(text):

    # "Phishing-resistant MFA" само по собі
    # не означає фішингову атаку.
    clean = re.sub(
        r"phishing[\s-]+resistant",
        "",
        text,
        flags=re.IGNORECASE
    )

    features = {
        name: bool(pattern.search(clean))
        for name, pattern in COMPILED.items()
    }

    # Навчальна симуляція не є реальною атакою.
    if features["simulation"]:
        return 0

    core = (
        features["phishing"]
        or features["deception"]
    )

    if not core:
        return 0

    score = 0

    if features["phishing"]:
        score += 2

    if features["deception"]:
        score += 2

    if features["delivery"]:
        score += 1

    if features["harm"]:
        score += 1

    if features["actor"]:
        score += 1

    if features["campaign"]:
        score += 1

    if (
        features["actor"]
        and features["delivery"]
        and features["harm"]
    ):
        score += 2

    if features["advice"] and not features["actor"]:
        score -= 3

    if features["education"] and not features["actor"]:
        score -= 4

    return max(0, score)


def evaluate(predictions, labels):

    tp = tn = fp = fn = 0

    for idx, prediction in predictions.items():

        actual = labels[idx]

        if prediction == 1 and actual == 1:
            tp += 1
        elif prediction == 0 and actual == 0:
            tn += 1
        elif prediction == 1 and actual == 0:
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


def main():

    for path in (FRAGMENTS, LABELS):
        if not path.exists():
            raise SystemExit(
                f"Не знайдено файл: {path.name}"
            )

    # Створюємо папку лише під час запуску програми.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for path in (RESULTS, PREDICTIONS, CONFIG):
        if path.exists():
            raise SystemExit(
                f"Файл {path.name} уже існує. "
                "Перезапис заборонено."
            )

    with LABELS.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:
        rows = list(csv.DictReader(file))

    if len(rows) != 60:
        raise SystemExit(
            "Помилка: потрібно 60 документів."
        )

    tune_labels = {}
    all_ids = set()
    split_counts = Counter()

    for row in rows:

        idx = int(row["id"])

        if idx in all_ids:
            raise SystemExit(
                f"Повторний ID: {idx}"
            )

        all_ids.add(idx)

        split = row["split_final"].strip()
        split_counts[split] += 1

        if split == "tune":
            tune_labels[idx] = int(
                row["verified_label"]
            )

    if split_counts != Counter({
        "tune": 20,
        "test": 40
    }):
        raise SystemExit(
            "Помилка розподілу 20/40."
        )

    if len(tune_labels) != 20:
        raise SystemExit(
            "Помилка: немає 20 tune-документів."
        )

    scores = {
        idx: 0
        for idx in tune_labels
    }

    best_fragments = {
        idx: ""
        for idx in tune_labels
    }

    fragments_count = Counter()

    with FRAGMENTS.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            idx = int(row["id"])

            # Прогнози тестових документів
            # на цьому етапі НЕ обчислюємо.
            if idx not in tune_labels:
                continue

            fragments_count[idx] += 1

            text = row["fragment_text"]

            fragment_score = (
                calculate_fragment_score(text)
            )

            if fragment_score > scores[idx]:
                scores[idx] = fragment_score
                best_fragments[idx] = text

    if any(
        fragments_count[idx] == 0
        for idx in tune_labels
    ):
        raise SystemExit(
            "Деякі tune-документи не мають фрагментів."
        )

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

    # Обираємо поріг за максимальним F1.
    # При рівності — менше FP, далі
    # вищий поріг (обережніша класифікація).
    best = max(
        threshold_rows,
        key=lambda row: (
            row["f1"],
            -row["FP"],
            row["threshold"]
        )
    )

    best_threshold = best["threshold"]

    with RESULTS.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(
                threshold_rows[0].keys()
            )
        )

        writer.writeheader()
        writer.writerows(threshold_rows)

    prediction_rows = []

    for idx in sorted(tune_labels):

        prediction_rows.append({
            "id": idx,
            "split": "tune",
            "actual_label": tune_labels[idx],
            "rule_score": scores[idx],
            "threshold": best_threshold,
            "predicted_label": int(
                scores[idx] >= best_threshold
            ),
            "evidence_fragment": (
                best_fragments[idx][:420]
            )
        })

    with PREDICTIONS.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(
                prediction_rows[0].keys()
            )
        )

        writer.writeheader()
        writer.writerows(prediction_rows)

    frozen = {
        "rule_version": RULE_VERSION,
        "threshold": best_threshold,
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
            frozen,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print()
    print("RULE-BASED: НАЛАШТУВАННЯ ЗАВЕРШЕНО")
    print("=" * 45)

    print(
        "Документів для налаштування:",
        len(tune_labels)
    )

    print(
        "Мітки tune:",
        dict(Counter(tune_labels.values()))
    )

    print("Обраний поріг:", best_threshold)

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
        "Тестові 40 документів НЕ оцінювалися."
    )
    print(
        "Початкові файли не змінено."
    )


if __name__ == "__main__":
    main()
