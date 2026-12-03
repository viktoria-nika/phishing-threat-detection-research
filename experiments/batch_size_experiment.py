
import csv
import json
import hashlib
import random
import statistics
import time
from pathlib import Path

from sentence_transformers import SentenceTransformer


# ==========================================
# 1. НАЛАШТУВАННЯ
# ==========================================

# Головна папка репозиторію
BASE = Path(__file__).resolve().parent.parent

FRAGMENTS = BASE / "data" / "fragmenty_60_token_safe.csv"
LABELS = BASE / "data" / "rozmitka_60_dlia_eksperymentu.csv"
AI_CONFIG = BASE / "configs" / "ai_semantic_frozen_config.json"
AI_MODEL = BASE / "models" / "ai_semantic_model.joblib"

# Окрема папка для результатів повторного експерименту
OUTPUT_DIR = BASE / "reruns" / "batch_size_experiment"

RESULTS_OUT = OUTPUT_DIR / "batch_size_results.csv"
SUMMARY_OUT = OUTPUT_DIR / "batch_size_summary.csv"
REPORT_OUT = OUTPUT_DIR / "batch_size_report.txt"

BATCH_SIZES = [8, 16, 32, 64]
REPEATS = 5
SEED = 42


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
# 3. ФУНКЦІЯ ВИМІРЮВАННЯ ЧАСУ
# ==========================================

def measure_embeddings(model, fragments, batch_size):

    start_time = time.perf_counter()

    processed = 0

    for start in range(
        0,
        len(fragments),
        batch_size
    ):

        batch = fragments[
            start:start + batch_size
        ]

        vectors = model.encode(
            batch,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        processed += len(vectors)

    elapsed = time.perf_counter() - start_time

    if processed != len(fragments):
        raise RuntimeError(
            "Не всі фрагменти оброблено."
        )

    return elapsed


# ==========================================
# 4. ОСНОВНА ПРОГРАМА
# ==========================================

def main():

    print()
    print("=" * 55)
    print("ЕКСПЕРИМЕНТ №4")
    print("ВПЛИВ BATCH SIZE НА ЧАС ОБРОБКИ")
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

    # Попередні результати не перезаписуємо.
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

    # Перевірка цілісності даних.
    if sha256(FRAGMENTS) != config["fragments_sha256"]:
        raise SystemExit(
            "SHA256 фрагментів не збігається."
        )

    if sha256(LABELS) != config["labels_sha256"]:
        raise SystemExit(
            "SHA256 міток не збігається."
        )

    if sha256(AI_MODEL) != config["classifier_sha256"]:
        raise SystemExit(
            "SHA256 AI-класифікатора не збігається."
        )

    labels = read_csv(LABELS)

    if len(labels) != 60:
        raise SystemExit(
            "Очікується 60 документів."
        )

    test_rows = [
        row for row in labels
        if row["split_final"].strip() == "test"
    ]

    test_ids = {
        int(row["id"])
        for row in test_rows
    }

    if len(test_rows) != 40 or len(test_ids) != 40:
        raise SystemExit(
            "Очікується 40 унікальних тестових ID."
        )

    fragments = []
    seen = set()

    for row in read_csv(FRAGMENTS):

        idx = int(row["id"])

        if idx not in test_ids:
            continue

        fragment_id = int(row["fragment_id"])
        key = (idx, fragment_id)

        if key in seen:
            raise SystemExit(
                f"Повторний фрагмент: {key}"
            )

        seen.add(key)

        if int(row["token_count"]) > 120:
            raise SystemExit(
                f"Завеликий фрагмент: {key}"
            )

        fragment_text = row["fragment_text"].strip()

        if not fragment_text:
            raise SystemExit(
                f"Порожній фрагмент: {key}"
            )

        fragments.append(fragment_text)

    if len(fragments) != 6447:
        raise SystemExit(
            "Очікується рівно 6447 фрагментів."
        )

    print()
    print("Документів:", len(test_ids))
    print("Фрагментів:", len(fragments))
    print("Розміри пакетів:", BATCH_SIZES)
    print("Повторів:", REPEATS)
    print("Пристрій: CPU")

    # ======================================
    # 5. ЗАВАНТАЖЕННЯ МОДЕЛІ
    # ======================================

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
        f"Завантаження: {loading_seconds:.4f} с"
    )

    # ======================================
    # 6. ПРОГРІВ МОДЕЛІ
    # ======================================

    print()
    print("Прогрів моделі...")

    model.encode(
        fragments[:64],
        batch_size=32,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    print("Прогрів завершено.")

    # ======================================
    # 7. ВИМІРЮВАННЯ
    # ======================================

    results = []
    measurements = {
        size: [] for size in BATCH_SIZES
    }

    rng = random.Random(SEED)

    for repeat in range(1, REPEATS + 1):

        print()
        print("=" * 55)
        print(f"ПОВТОР {repeat} ІЗ {REPEATS}")
        print("=" * 55)

        # Міняємо порядок тестів.
        order = BATCH_SIZES.copy()
        rng.shuffle(order)

        for batch_size in order:

            print()
            print(f"Перевірка batch_size={batch_size}")

            elapsed = measure_embeddings(
                model,
                fragments,
                batch_size
            )

            measurements[batch_size].append(elapsed)

            results.append({
                "repeat": repeat,
                "batch_size": batch_size,
                "fragments": len(fragments),
                "seconds": round(elapsed, 6),
                "fragments_per_second": round(
                    len(fragments) / elapsed, 4
                )
            })

            print(
                f"Час: {elapsed:.4f} с"
            )

            print(
                "Продуктивність: "
                f"{len(fragments) / elapsed:.2f} "
                "фрагм./с"
            )

    # ======================================
    # 8. СТАТИСТИЧНИЙ АНАЛІЗ
    # ======================================

    summary = []

    for batch_size in BATCH_SIZES:

        times = measurements[batch_size]

        mean_time = statistics.mean(times)
        median_time = statistics.median(times)
        min_time = min(times)
        max_time = max(times)
        std_time = statistics.stdev(times)

        throughput = (
            len(fragments) / mean_time
        )

        summary.append({
            "batch_size": batch_size,
            "fragments": len(fragments),
            "repeats": REPEATS,
            "mean_seconds": round(mean_time, 6),
            "median_seconds": round(median_time, 6),
            "min_seconds": round(min_time, 6),
            "max_seconds": round(max_time, 6),
            "std_seconds": round(std_time, 6),
            "fragments_per_second": round(
                throughput, 4
            )
        })

    # Менший час — краща продуктивність.
    best = min(
        summary,
        key=lambda row: row["mean_seconds"]
    )

    # Відносне порівняння з batch_size=32
    baseline = next(
        row for row in summary
        if row["batch_size"] == 32
    )

    speedup = (
        baseline["mean_seconds"] / best["mean_seconds"]
    )

    # ======================================
    # 9. ЗБЕРЕЖЕННЯ CSV
    # ======================================

    write_csv(RESULTS_OUT, results)
    write_csv(SUMMARY_OUT, summary)

    # ======================================
    # 10. ТЕКСТОВИЙ ЗВІТ
    # ======================================

    report_lines = [
        "ЕКСПЕРИМЕНТ №4",
        "Вплив batch_size на генерацію embeddings",
        "=" * 55,
        "",
        f"Модель: {config['model_name']}",
        "Пристрій: CPU",
        f"Фрагментів: {len(fragments)}",
        f"Документів: {len(test_ids)}",
        f"Повторів: {REPEATS}",
        f"Seed порядку тестів: {SEED}",
        f"Час завантаження: {loading_seconds:.4f} с",
        "",
        "Прогрів моделі виконано.",
        "Завантаження не входить у вимірювання.",
        "Використано однакові текстові дані.",
        "Навчена модель не змінювалася.",
        "",
        "РЕЗУЛЬТАТИ",
        "=" * 55
    ]

    for row in summary:

        report_lines += [
            "",
            f"Batch size: {row['batch_size']}",
            f"Середній час: {row['mean_seconds']:.4f} с",
            f"Медіана: {row['median_seconds']:.4f} с",
            f"Мінімум: {row['min_seconds']:.4f} с",
            f"Максимум: {row['max_seconds']:.4f} с",
            (
                "Стандартне відхилення: "
                f"{row['std_seconds']:.4f} с"
            ),
            (
                "Продуктивність: "
                f"{row['fragments_per_second']:.2f} "
                "фрагм./с"
            ),
        ]

    report_lines += [
        "",
        "ПІДСУМОК",
        "=" * 55,
        (
            "Найменший середній час: "
            f"batch_size={best['batch_size']}"
        ),
        (
            "Середній час найкращого варіанта: "
            f"{best['mean_seconds']:.4f} с"
        ),
        (
            "Прискорення відносно batch_size=32: "
            f"{speedup:.4f} раза"
        ),
        "",
        "Примітка: оцінювалася продуктивність,",
        "а не якість класифікації.",
        "Результати стосуються цього обладнання.",
        "Вимірювався лише етап embeddings.",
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

    # ======================================
    # 11. ПІДСУМКИ В ТЕРМІНАЛІ
    # ======================================

    print()
    print("=" * 55)
    print("ЕКСПЕРИМЕНТ №4 ЗАВЕРШЕНО")
    print("=" * 55)

    for row in summary:
        print()
        print(f"Batch size: {row['batch_size']}")
        print(
            f"Середній час: "
            f"{row['mean_seconds']:.4f} с"
        )
        print(
            f"Продуктивність: "
            f"{row['fragments_per_second']:.2f} "
            "фрагм./с"
        )

    print()
    print(
        f"Найшвидший варіант: "
        f"batch_size={best['batch_size']}"
    )

    print(
        f"Прискорення відносно 32: "
        f"{speedup:.4f} раза"
    )

    print()
    print("Створено файли:")
    print(RESULTS_OUT.name)
    print(SUMMARY_OUT.name)
    print(REPORT_OUT.name)

    print()
    print("Початкові дані та модель не змінено.")


if __name__ == "__main__":
    main()
