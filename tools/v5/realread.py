"""Read a text region from a local video without storing the crop."""
import argparse
import cv2
from ocr import distance, read

parser = argparse.ArgumentParser()
parser.add_argument("video")
for field in ("frame", "x", "y", "width", "height"):
    parser.add_argument(field, type=int)
parser.add_argument("--expected", help="Uppercase ASCII letters and digits")
args = parser.parse_args()
cap = cv2.VideoCapture(args.video)
cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
ok, image = cap.read()
cap.release()
if not ok or min(args.x, args.y, args.frame) < 0:
    parser.error("Invalid frame or coordinates")
right, bottom = args.x + args.width, args.y + args.height
if min(args.width, args.height) < 1 or right > image.shape[1] or bottom > image.shape[0]:
    parser.error("Invalid region")
result = read(image[args.y:bottom, args.x:right])
print(result)
if args.expected is not None:
    print("Edit distance", distance(result, args.expected))
