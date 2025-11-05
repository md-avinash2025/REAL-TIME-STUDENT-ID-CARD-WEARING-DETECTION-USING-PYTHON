# id_card_detector.py
import cv2
import numpy as np
import time
import argparse
import math

parser = argparse.ArgumentParser(description="Real-time Student ID Card Wearing Detection (OpenCV-only)")
parser.add_argument("--cascade", type=str, default="haarcascade_frontalface_default.xml",
                    help="path to Haar cascade xml file for face detection")
parser.add_argument("--camera", type=int, default=0, help="camera device index")
parser.add_argument("--min-card-area", type=int, default=1500, help="minimum contour area to consider as card")
parser.add_argument("--show-roi", action="store_true", help="draw ROI used for card detection")
args = parser.parse_args()

# Load Haar cascade
face_cascade = cv2.CascadeClassifier(args.cascade)
if face_cascade.empty():
    raise IOError("Could not load face cascade. Check path: " + args.cascade)

cap = cv2.VideoCapture(args.camera)
if not cap.isOpened():
    raise IOError("Cannot open webcam")

def find_card_in_roi(roi_color, min_area=1500):
    """Return bbox of best candidate card detected in roi_color or None."""
    gray = cv2.cvtColor(roi_color, cv2.COLOR_BGR2GRAY)
    # Equalize & blur to reduce noise
    gray = cv2.equalizeHist(gray)
    gray = cv2.GaussianBlur(gray, (5,5), 0)

    # Edge detection
    edges = cv2.Canny(gray, 50, 150)
    # Morph close to join edges
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5,5))
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    best_score = 0.0
    h, w = gray.shape
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue
        # approximate polygon
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
        if len(approx) != 4:
            # require 4-sided rectangle-like shape
            continue
        # bounding box & aspect ratio
        x,y,ww,hh = cv2.boundingRect(approx)
        ar = ww / float(hh) if hh > 0 else 0
        if ar < 0.9 or ar > 2.5:
            # allow somewhat wide range (cards ~1.6). tune if needed.
            continue
        # score: edge density inside bounding box
        sub = edges[y:y+hh, x:x+ww]
        nonzeros = cv2.countNonZero(sub)
        density = nonzeros / float(max(1, ww*hh))
        # score combine density and area proportion
        score = density * math.log(area+1)
        if score > best_score:
            best_score = score
            best = (x,y,ww,hh,score)
    return best

last_status = "UNKNOWN"
last_switch = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(frame_gray, scaleFactor=1.1, minNeighbors=5, minSize=(60,60))

    id_detected = False
    draw_boxes = []

    for (x,y,w,h) in faces:
        # draw face box
        cv2.rectangle(frame, (x,y), (x+w,y+h), (200,200,0), 2)
        # define ROI below face where an ID card would normally hang (adjust factors as needed)
        roi_y1 = y + h
        roi_y2 = y + h + int(1.0 * h)  # extend 1.0 * face height downward
        roi_x1 = max(0, x - int(0.3*w))
        roi_x2 = min(frame.shape[1], x + w + int(0.3*w))
        # clamp
        if roi_y1 >= frame.shape[0]:
            continue
        roi_y2 = min(roi_y2, frame.shape[0]-1)
        roi = frame[roi_y1:roi_y2, roi_x1:roi_x2]

        if args.show_roi:
            cv2.rectangle(frame, (roi_x1, roi_y1), (roi_x2, roi_y2), (50,150,50), 1)

        cand = find_card_in_roi(roi, min_area=args.min_card_area)
        if cand is not None:
            cx,cy,cw,ch,score = cand
            # convert to frame coords
            fx1 = roi_x1 + cx
            fy1 = roi_y1 + cy
            fx2 = fx1 + cw
            fy2 = fy1 + ch
            cv2.rectangle(frame, (fx1,fy1), (fx2,fy2), (0,255,0), 2)
            cv2.putText(frame, f"ID (score:{score:.2f})", (fx1, fy1-8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0),2)
            id_detected = True
            break  # if multiple faces, stop after first detection

    # basic smoothing (prevent flicker)
    now = time.time()
    if id_detected:
        last_status = "ID FOUND"
        last_switch = now
    else:
        # if recently had id, allow short grace period to avoid flicker
        if now - last_switch < 0.6 and last_status == "ID FOUND":
            pass
        else:
            last_status = "NO ID"

    # overlay status
    color = (0,255,0) if last_status=="ID FOUND" else (0,0,255)
    cv2.putText(frame, last_status, (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)

    cv2.imshow("Real-time ID Card Detection", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == 27:  # ESC to quit
        break

cap.release()
cv2.destroyAllWindows()