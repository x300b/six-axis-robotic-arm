"""Detect colored workpieces and transform image centroids to a calibrated plane."""
import argparse
import json
import cv2
import numpy as np

def detect(frame, homography):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    masks = cv2.inRange(hsv, (0, 100, 80), (10, 255, 255)) | cv2.inRange(hsv, (170, 100, 80), (179, 255, 255))
    masks = cv2.morphologyEx(masks, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(masks, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        if cv2.contourArea(contour) < 500:
            continue
        moments = cv2.moments(contour)
        if not moments["m00"]:
            continue
        x, y = (moments[k] / moments["m00"] for k in ("m10", "m01"))
        point = cv2.perspectiveTransform(np.array([[[x, y]]], dtype=np.float32), homography)[0, 0]
        yield {"pixel": [x, y], "position_mm": point.tolist()}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("calibration", help="JSON 3x3 image-to-plane homography")
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()
    with open(args.calibration) as file:
        matrix = np.array(json.load(file), dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("Expected a finite 3x3 homography.")
    camera = cv2.VideoCapture(args.camera)
    try:
        while camera.isOpened():
            ok, frame = camera.read()
            if not ok:
                break
            print(json.dumps(list(detect(frame, matrix))))
    finally:
        camera.release()

if __name__ == "__main__":
    main()

