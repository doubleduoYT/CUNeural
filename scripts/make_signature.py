"""Print a signature spec from a runner capture without storing its image."""
import argparse
import json

import cv2

from cuneural.vision_signatures import signature


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("region", nargs=4, type=int)
    parser.add_argument("--max-bits", type=int, default=8)
    args = parser.parse_args()
    frame = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
    x, y, w, h = args.region
    if frame is None or min(x, y) < 0 or min(w, h) <= 0 or y + h > frame.shape[0] or x + w > frame.shape[1]:
        parser.error("Specify a readable image and a contained region.")
    print(json.dumps({
        "signature": f"{signature(frame[y:y+h, x:x+w]):032x}", "region": args.region,
        "max_bits": args.max_bits,
    }))


if __name__ == "__main__":
    main()
