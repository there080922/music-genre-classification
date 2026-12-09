from pathlib import Path

import soundfile as sf

from feature_extraction import SAMPLE_RATE, SEGMENT_DURATION, load_audio


MIN_FILES_PER_GENRE = 5


def validate_dataset(dataset_path):
    dataset_path = Path(dataset_path)
    if not dataset_path.is_dir():
        raise FileNotFoundError(f"Folder dataset tidak ditemukan: {dataset_path}")

    genre_folders = sorted(
        folder for folder in dataset_path.iterdir() if folder.is_dir()
    )
    if not genre_folders:
        raise ValueError(
            "Folder dataset harus berisi subfolder genre yang memiliki file audio."
        )

    valid_by_genre = {}
    invalid_files = []
    details = []
    checked_files = 0
    file_genres = {}
    duplicate_file_ids = set()

    for genre_folder in genre_folders:
        valid_count = 0
        for audio_path in sorted(genre_folder.iterdir()):
            if not audio_path.is_file():
                continue
            checked_files += 1
            item = {
                "genre": genre_folder.name,
                "file": audio_path.name,
                "path": str(audio_path),
                "format": audio_path.suffix.lower().lstrip("."),
                "duration_seconds": None,
                "sample_rate_hz": None,
                "segments": 0,
                "status": "invalid",
                "reason": "",
            }
            if audio_path.suffix.lower() != ".wav":
                item["reason"] = "Ekstraksi dataset saat ini hanya mendukung WAV."
                invalid_files.append({
                    "genre": item["genre"],
                    "file": item["file"],
                    "masalah": item["reason"],
                })
                details.append(item)
                continue

            previous_genre = file_genres.get(audio_path.stem)
            if previous_genre is not None and previous_genre != genre_folder.name:
                duplicate_file_ids.add(audio_path.stem)
                item["reason"] = (
                    f"Nama file juga digunakan oleh genre '{previous_genre}'; "
                    "ID file harus unik antar-genre."
                )
                invalid_files.append({
                    "genre": item["genre"],
                    "file": item["file"],
                    "masalah": item["reason"],
                })
                details.append(item)
                continue
            file_genres[audio_path.stem] = genre_folder.name

            try:
                audio_info = sf.info(audio_path)
                audio = load_audio(audio_path)
            except (OSError, ValueError, RuntimeError) as error:
                item["reason"] = str(error)
                invalid_files.append({
                    "genre": item["genre"],
                    "file": item["file"],
                    "masalah": item["reason"],
                })
                details.append(item)
                continue

            duration = len(audio) / SAMPLE_RATE
            item["duration_seconds"] = round(float(audio_info.duration), 3)
            item["sample_rate_hz"] = int(audio_info.samplerate)
            item["segments"] = int(duration // SEGMENT_DURATION)
            if duration < SEGMENT_DURATION:
                item["reason"] = (
                    f"Durasi {duration:.2f} detik; minimal "
                    f"{SEGMENT_DURATION} detik."
                )
                invalid_files.append({
                    "genre": item["genre"],
                    "file": item["file"],
                    "masalah": item["reason"],
                })
                details.append(item)
                continue
            item["status"] = "valid"
            valid_count += 1
            details.append(item)

        valid_by_genre[genre_folder.name] = valid_count

    issues = []
    if len(genre_folders) < 2:
        issues.append("Dataset harus memiliki minimal dua genre.")
    if duplicate_file_ids:
        duplicate_names = ", ".join(sorted(duplicate_file_ids))
        issues.append(
            "Nama file harus unik antar-genre karena digunakan sebagai ID grup "
            f"cross-validation: {duplicate_names}."
        )
    for genre, count in valid_by_genre.items():
        if count < MIN_FILES_PER_GENRE:
            issues.append(
                f"Genre '{genre}' memiliki {count} file valid; "
                f"minimal {MIN_FILES_PER_GENRE} file diperlukan untuk 5-fold."
            )

    valid_files = sum(valid_by_genre.values())
    return {
        "dataset_path": str(dataset_path),
        "genre_count": len(genre_folders),
        "checked_files": checked_files,
        "valid_files": valid_files,
        "segment_count": sum(
            item["segments"] for item in details if item["status"] == "valid"
        ),
        "invalid_files": invalid_files,
        "invalid_count": len(invalid_files),
        "files": details,
        "valid_by_genre": valid_by_genre,
        "issues": issues,
        "trainable": not issues,
    }
