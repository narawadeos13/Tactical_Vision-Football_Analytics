from ultralytics import YOLO
import supervision as sv
import cv2
import numpy as np
from collections import defaultdict

# =====================================
# MODELS
# =====================================

PLAYER_MODEL = r"C:\Users\om\OneDrive\Documents\Football_Analysis\Model\detection.pt"
CALIB_MODEL = r"C:\Users\om\OneDrive\Documents\Football_Analysis\Model\calibaration.pt"

VIDEO_PATH = r"C:\Users\om\OneDrive\Documents\Football_Analysis\Input\sample_match.mp4"

player_model = YOLO(PLAYER_MODEL)
calib_model = YOLO(CALIB_MODEL)

tracker = sv.ByteTrack()

# =====================================
# FIELD COORDINATES
# =====================================

FIELD_POINTS = {
    "Circle left": (36,34),
    "Circle right": (69,34),
    "Circle central": (52.5,34),
    "Middle line": (52.5,34),

    "Big rect. left main": (16.5,34),
    "Big rect. left top": (16.5,13.84),
    "Big rect. left bottom": (16.5,54.16),

    "Big rect. right main": (88.5,34),
    "Big rect. right top": (88.5,13.84),
    "Big rect. right bottom": (88.5,54.16),

    "Small rect. left main": (5.5,34),
    "Small rect. left top": (5.5,24.84),
    "Small rect. left bottom": (5.5,43.16),

    "Small rect. right main": (99.5,34),
    "Small rect. right top": (99.5,24.84),
    "Small rect. right bottom": (99.5,43.16),

    "Goal left post left": (0,30.34),
    "Goal left post right": (0,37.66),

    "Goal right post left": (105,30.34),
    "Goal right post right": (105,37.66),
}

# =====================================
# VIDEO
# =====================================

cap = cv2.VideoCapture(VIDEO_PATH)

while True:

    ret, frame = cap.read()

    if not ret:
        break

    img_h, img_w = frame.shape[:2]

    # =====================================
    # CALIBRATION
    # =====================================

    cal_result = calib_model(
        frame,
        conf=0.02,
        verbose=False
    )[0]

    clusters = defaultdict(list)

    for box in cal_result.boxes:

        cls = int(box.cls[0])

        name = calib_model.names[cls]

        if name not in FIELD_POINTS:
            continue

        conf = float(box.conf[0])

        if conf < 0.02:
            continue

        x1,y1,x2,y2 = box.xyxy[0]

        cx = float((x1+x2)/2)
        cy = float((y1+y2)/2)

        clusters[name].append((cx,cy))

    landmarks = []

    for name, pts in clusters.items():

        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]

        lx = np.mean(xs)
        ly = np.mean(ys)

        fx,fy = FIELD_POINTS[name]

        landmarks.append(
            (lx,ly,fx,fy)
        )

        cv2.circle(
            frame,
            (int(lx),int(ly)),
            8,
            (0,0,255),
            -1
        )

    # =====================================
    # PLAYER DETECTION
    # =====================================

    result = player_model(
        frame,
        conf=0.30,
        verbose=False
    )[0]

    detections = sv.Detections.from_ultralytics(
        result
    )

    detections = tracker.update_with_detections(
        detections
    )

    # =====================================
    # TACTICAL BOARD
    # =====================================

    tactical = np.zeros(
        (680,1050,3),
        dtype=np.uint8
    )

    tactical[:] = (34,139,34)

    cv2.rectangle(
        tactical,
        (0,0),
        (1049,679),
        (255,255,255),
        2
    )

    cv2.line(
        tactical,
        (525,0),
        (525,680),
        (255,255,255),
        2
    )

    cv2.circle(
        tactical,
        (525,340),
        90,
        (255,255,255),
        2
    )

    cv2.rectangle(
        tactical,
        (0,180),
        (165,500),
        (255,255,255),
        2
    )

    cv2.rectangle(
        tactical,
        (885,180),
        (1049,500),
        (255,255,255),
        2
    )

    # =====================================
    # PLAYERS
    # =====================================

    for box, track_id, cls in zip(
        detections.xyxy,
        detections.tracker_id,
        detections.class_id
    ):

        if track_id is None:
            continue

        if int(cls) != 2:
            continue

        x1,y1,x2,y2 = box

        foot_x = float((x1+x2)/2)
        foot_y = float(y2)

        # DRAW PLAYER
        cv2.rectangle(
            frame,
            (int(x1),int(y1)),
            (int(x2),int(y2)),
            (0,255,0),
            2
        )

        cv2.putText(
            frame,
            str(track_id),
            (int(x1),int(y1)-5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0,255,0),
            2
        )

        if len(landmarks) < 3:
            continue

        anchors = []

        for lx,ly,fx,fy in landmarks:

            dist = np.sqrt(
                (foot_x-lx)**2 +
                (foot_y-ly)**2
            )

            anchors.append(
                (
                    dist,
                    lx,
                    ly,
                    fx,
                    fy
                )
            )

        anchors.sort(
            key=lambda x:x[0]
        )

        anchors = anchors[:3]

        weighted_x = 0
        weighted_y = 0
        weight_sum = 0

        for dist,lx,ly,fx,fy in anchors:

            if dist < 1:
                dist = 1

            weight = 1/dist

            dx = foot_x - lx
            dy = foot_y - ly

            scale = 0.08

            px = fx + dx*scale
            py = fy + dy*scale

            weighted_x += px*weight
            weighted_y += py*weight

            weight_sum += weight

        if weight_sum == 0:
            continue

        pitch_x = weighted_x/weight_sum
        pitch_y = weighted_y/weight_sum

        pitch_x = max(0,min(105,pitch_x))
        pitch_y = max(0,min(68,pitch_y))

        tx = int(
            (pitch_x/105)*1050
        )

        ty = int(
            (pitch_y/68)*680
        )

        cv2.circle(
            tactical,
            (tx,ty),
            8,
            (255,0,0),
            -1
        )

        cv2.putText(
            tactical,
            str(track_id),
            (tx+5,ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (255,255,255),
            1
        )

    # =====================================
    # COMBINE
    # =====================================

    frame_small = cv2.resize(
        frame,
        (700,500)
    )

    tactical_small = cv2.resize(
        tactical,
        (700,500)
    )

    combined = np.hstack(
        (
            frame_small,
            tactical_small
        )
    )

    cv2.imshow(
        "Football Analytics",
        combined
    )

    key = cv2.waitKey(1)

    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()
