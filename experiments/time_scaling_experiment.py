
import csv
import json
import hashlib
import statistics
import time
from pathlib import Path

from sentence_transformers import SentenceTransformer


# ============================================
# 1. НАЛАШТУВАННЯ ЕКСПЕРИМЕНТУ
# ============================================

# Головна папка репозиторію
BASE = Path(__file__).resolve().parent.parent

FRAGMENTS = BASE / "data" / "fragmenty_60_token_safe.csv"
LABELS = BASE / "data" / "rozmitka_60_dlia_eksperymentu.csv"
AI_CONFIG = BASE / "configs" / "ai_semantic_frozen_config.json"
AI_MODEL = BASE / "models" / "ai_semantic_model.joblib"

# Нові файли результатів
OUTPUT_DIR = BASE / "reruns" / "time_scaling_experiment"

RESULTS_OUT = OUTPUT_DIR / "time_scaling_results.csv"
SUMMARY_OUT = OUTPUT_DIR / "time_scaling_summary.csv"
REPORT_OUT = OUTPUT_DIR / "time_scaling_report.txt"

SIZES = [500, 1000, 3000, 6447]
REPEATS = 5
BATCH_SIZE = 32


# ============================================
# 2. ДОПОМІЖНІ ФУНКЦІЇ
# ============================================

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


# ============================================
# 3. ЗАВАНТАЖЕННЯ ДАНИХ
# ============================================

def main():

    print()
    print("=" * 55)
    print("ЕКСПЕРИМЕНТ №3")
    print("ЗАЛЕЖНІСТЬ ЧАСУ ВІД КІЛЬКОСТІ ФРАГМЕНТІВ")
    print("=" * 55)

    required = [
        FRAGMENTS,
        LABELS,
        AI_CONFIG,
        AI_MODEL
    ]

    for path in required:
        if not path.is_file():
            raise SystemExit(
                f"Не знайдено файл: {path.name}"
            )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Не перезаписуємо попередні результати
    for path in [
        RESULTS_OUT,
        SUMMARY_OUT,
        REPORT_OUT
    ]:
        if path.exists():
            raise SystemExit(
                f"Файл {path.name} уже існує. "
                "Перезапис заборонено."
            )

    with AI_CONFIG.open(
        "r",
        encoding="utf-8"
    ) as file:
        config = json.load(file)

    if sha256(FRAGMENTS) != config["fragments_sha256"]:
        raise SystemExit(
            "Контрольна сума фрагментів не збігається."
        )

    if sha256(LABELS) != config["labels_sha256"]:
        raise SystemExit(
            "Контрольна сума міток не збігається."
        )

    if sha256(AI_MODEL) != config["classifier_sha256"]:
        raise SystemExit(
            "Контрольна сума AI-класифікатора не збігається."
        )

    labels = read_csv(LABELS)

    if len(labels) != 60:
        raise SystemExit(
            "Очікується 60 документів у таблиці міток."
        )

    test_ids = {
        int(row["id"])
        for row in labels
        if row["split_final"].strip() == "test"
    }

    if len(test_ids) != 40:
        raise SystemExit(
            "Очікується рівно 40 тестових документів."
        )

    fragments = []

    for row in read_csv(FRAGMENTS):

        idx = int(row["id"])

        if idx not in test_ids:
            continue

        if int(row["token_count"]) > 120:
            raise SystemExit(
                f"Перевищено 120 токенів: ID {idx}"
            )

        text = row["fragment_text"].strip()

        if not text:
            raise SystemExit(
                f"Порожній фрагмент: ID {idx}"
            )

        fragments.append(text)

    print()
    print("Тестових документів:", len(test_ids))
    print("Текстових фрагментів:", len(fragments))
    print("Повторів:", REPEATS)
    print("Розмір пакета:", BATCH_SIZE)

    if len(fragments) != 6447:
        raise SystemExit(
            "Кількість фрагментів не дорівнює 6447."
        )

    # ========================================
    # 4. ЗАВАНТАЖЕННЯ МОДЕЛІ ШІ
    # ========================================

    print()
    print("Завантаження моделі ШІ...")

    loading_start = time.perf_counter()

    model = SentenceTransformer(
        config["model_name"],
        device="cpu"
    )

    loading_seconds = (
        time.perf_counter() - loading_start
    )

    if int(model.max_seq_length) < 120:
        raise SystemExit(
            "Ліміт токенів моделі змінився."
        )

    print(
        f"Час завантаження: {loading_seconds:.4f} с"
    )

    # ========================================
    # 5. ПРОГРІВ МОДЕЛІ
    # ========================================

    # Перший виклик може мати додаткові
    # витрати на ініціалізацію обчислень.
    # Прогрів не включаємо в результати.

    print()
    print("Прогрів моделі...")

    model.encode(
        fragments[:BATCH_SIZE],
        batch_size=BATCH_SIZE,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    print("Прогрів завершено.")

    # ========================================
    # 6. ЕКСПЕРИМЕНТ ПРОДУКТИВНОСТІ
    # ========================================

    results = []
    summary = []

    for size in SIZES:

        print()
        print("=" * 55)
        print(f"ТЕСТ: {size} ФРАГМЕНТІВ")
        print("=" * 55)

        # Використовуємо фіксований набір
        # фрагментів для кожного розміру.
        test_texts = fragments[:size]

        measurements = []

        for repeat in range(1, REPEATS + 1):

            start_time = time.perf_counter()

            # Та сама пакетна генерація embeddings,
            # що й у попередньому експерименті.
            for start in range(
                0,
                len(test_texts),
                BATCH_SIZE
            ):

                batch = test_texts[
                    start:start + BATCH_SIZE
                ]

                vectors = model.encode(
                    batch,
                    batch_size=BATCH_SIZE,
                    show_progress_bar=False,
                    convert_to_numpy=True,
                    normalize_embeddings=True
                )

            elapsed = (
                time.perf_counter() - start_time
            )

            measurements.append(elapsed)

            results.append({
                "fragments": size,
                "repeat": repeat,
                "seconds": round(elapsed, 6),
                "seconds_per_fragment": round(
                    elapsed / size, 8
                )
            })

            print(
                f"Повтор {repeat}/{REPEATS}: "
                f"{elapsed:.4f} с"
            )

        # ====================================
        # 7. СТАТИСТИЧНІ ПОКАЗНИКИ
        # ====================================

        avg_time = statistics.mean(measurements)
        median_time = statistics.median(measurements)
        min_time = min(measurements)
        max_time = max(measurements)

        std_time = statistics.stdev(measurements)

        fragments_per_second = (
            size / avg_time
        )

        avg_per_fragment = (
            avg_time / size
        )

        summary.append({
            "fragments": size,
            "repeats": REPEATS,
            "mean_seconds": round(avg_time, 6),
            "median_seconds": round(median_time, 6),
            "min_seconds": round(min_time, 6),
            "max_seconds": round(max_time, 6),
            "std_seconds": round(std_time, 6),
            "mean_seconds_per_fragment": round(
                avg_per_fragment, 8
            ),
            "fragments_per_second": round(
                fragments_per_second, 4
            )
        })

        print()
        print(f"Середній час: {avg_time:.4f} с")
        print(f"Медіана: {median_time:.4f} с")
        print(f"Мінімум: {min_time:.4f} с")
        print(f"Максимум: {max_time:.4f} с")
        print(f"Стандартне відхилення: {std_time:.4f} с")
        print(
            f"Швидкість: "
            f"{fragments_per_second:.2f} фрагм./с"
        )

    # ========================================
    # 8. ЗБЕРЕЖЕННЯ РЕЗУЛЬТАТІВ
    # ========================================

    write_csv(RESULTS_OUT, results)
    write_csv(SUMMARY_OUT, summary)

    report_lines = [
        "ЕКСПЕРИМЕНТ №3",
        "Залежність часу від кількості фрагментів",
        "=" * 55,
        "",
        f"Документів: {len(test_ids)}",
        f"Усього фрагментів: {len(fragments)}",
        f"Модель: {config['model_name']}",
        "Пристрій: CPU",
        f"Розмір пакета: {BATCH_SIZE}",
        f"Кількість повторів: {REPEATS}",
        f"Час завантаження: {loading_seconds:.4f} с",
        "",
        "Вимірюється лише генерація embeddings.",
        "Прогрів моделі не входить у вимірювання.",
        "Кожен тест використовує перші N фрагментів.",
        "Модель та параметри не змінювалися.",
        "",
        "РЕЗУЛЬТАТИ",
        "=" * 55
    ]

    for row in summary:

        report_lines += [
            "",
            f"Фрагментів: {row['fragments']}",
            f"Середній час: {row['mean_seconds']:.4f} с",
            f"Медіана: {row['median_seconds']:.4f} с",
            f"Мінімум: {row['min_seconds']:.4f} с",
            f"Максимум: {row['max_seconds']:.4f} с",
            f"Стандартне відхилення: {row['std_seconds']:.4f} с",
            (
                "Продуктивність: "
                f"{row['fragments_per_second']:.2f} "
                "фрагм./с"
            ),
        ]

    report_lines += [
        "",
        "ПРИМІТКИ",
        "Результати отримані на одному комп'ютері.",
        "Завантаження моделі виміряне окремо.",
        "Оцінка точності класифікації не проводилася.",
        "Вимірювання не включають читання CSV.",
        "Результати залежать від умов виконання.",
        "",
        "SHA256 фрагментів:",
        sha256(FRAGMENTS),
        "",
        "SHA256 міток:",
        sha256(LABELS),
    ]

    REPORT_OUT.write_text(
        "\n".join(report_lines),
        encoding="utf-8"
    )

    print()
    print("=" * 55)
    print("ЕКСПЕРИМЕНТ №3 ЗАВЕРШЕНО")
    print("=" * 55)

    print()
    print("Створено файли:")
    print(RESULTS_OUT.name)
    print(SUMMARY_OUT.name)
    print(REPORT_OUT.name)

    print()
    print("Початкові файли та модель не змінено.")


if __name__ == "__main__":
    main()
