import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from training import evaluate_best_confusion, parse_args, run_training


def main():
    arguments = parse_args()
    if not arguments.features.exists():
        raise FileNotFoundError(
            f"Data fitur tidak ditemukan: {arguments.features}\n"
            "Unduh dataset GTZAN ke dataset/genres_original, "
            "lalu jalankan: python src/extract_dataset.py"
        )
    if arguments.confusion_only:
        evaluate_best_confusion(arguments.features, arguments.results)
        return
    run_training(arguments.features, arguments.model, arguments.results)


if __name__ == "__main__":
    main()