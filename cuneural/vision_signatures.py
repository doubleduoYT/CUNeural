"""Compact perceptual signatures for fixed UI regions."""
import cv2
import numpy as np


def signature(gray):
    small = cv2.resize(gray, (17, 8), interpolation=cv2.INTER_AREA)
    differences = np.diff(small.astype(np.int16), axis=1) > 2
    return int.from_bytes(np.packbits(differences.ravel()).tobytes(), "big")


def matches(gray, expected, max_bits):
    return float(gray.std()) >= 2 and (signature(gray) ^ expected).bit_count() <= max_bits
