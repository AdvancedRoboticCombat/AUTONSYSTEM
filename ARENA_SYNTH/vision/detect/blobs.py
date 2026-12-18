import cv2
import numpy as np


def arena_mask(gray: np.ndarray) -> np.ndarray:
    """Largest bright region of a lit frame is the arena floor; everything
    outside it (crowd, lights, walls) generates motion we never want."""
    blur = cv2.GaussianBlur(gray, (15, 15), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, np.ones((31, 31), np.uint8))
    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.full(gray.shape, 255, np.uint8)
    hull = cv2.convexHull(max(contours, key=cv2.contourArea))
    mask = np.zeros(gray.shape, np.uint8)
    cv2.fillConvexPoly(mask, hull, 255)
    return mask
