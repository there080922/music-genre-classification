import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from feature_extraction import SEGMENT_SAMPLES, extract_features


def test_feature_dimensions():
    segment = np.random.default_rng(42).normal(0, 0.1, SEGMENT_SAMPLES)
    mfcc, chroma, fusion = extract_features(segment)
    assert mfcc.shape == (40,)
    assert chroma.shape == (24,)
    assert fusion.shape == (64,)
