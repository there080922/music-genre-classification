import numpy as np

from feature_extraction import extract_file_features


def align_probabilities(model, classes, probability):
    return {
        str(label): float(prob)
        for label, prob in zip(model.classes_, probability)
    }


def predict_audio(audio_path, artifact):
    mfcc, chroma, fusion, duration = extract_file_features(audio_path)

    if artifact["type"] == "late":
        mfcc_scaled = artifact["scaler_mfcc"].transform(mfcc)
        chroma_scaled = artifact["scaler_chroma"].transform(chroma)
        mfcc_probabilities = artifact["model_mfcc"].predict_proba(mfcc_scaled)
        chroma_probabilities = artifact["model_chroma"].predict_proba(chroma_scaled)

        classes = [str(value) for value in artifact["model_mfcc"].classes_]
        chroma_model_classes = [str(value) for value in artifact["model_chroma"].classes_]
        if classes != chroma_model_classes:
            raise ValueError("Urutan kelas MFCC dan Chroma tidak sama.")

        mfcc_segment = mfcc_probabilities.mean(axis=0)
        chroma_segment = chroma_probabilities.mean(axis=0)
        final_segment = (mfcc_segment + chroma_segment) / 2.0
        detail = {
            "mfcc": mfcc_segment,
            "chroma": chroma_segment,
            "fusion": final_segment,
        }
        return classes, final_segment, detail, duration

    feature_type = artifact.get("feature", "fusion")
    features = {
        "mfcc": mfcc,
        "chroma": chroma,
        "fusion": fusion,
    }[feature_type]
    probabilities = artifact["model"].predict_proba(
        artifact["scaler"].transform(features)
    )
    classes = [str(value) for value in artifact["model"].classes_]
    averaged = probabilities.mean(axis=0)
    detail = {feature_type: averaged}
    return classes, averaged, detail, duration
