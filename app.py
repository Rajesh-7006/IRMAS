from flask import Flask, render_template, request, redirect, url_for, session, jsonify, Response
import cv2
import numpy as np
import onnxruntime as ort
import threading
import time
import math
import webbrowser
import os
import shutil


app = Flask(__name__)


# ==========================================================
# FLASK SESSION
# ==========================================================

app.secret_key = "IRMAS_SECRET_KEY_2026"


# ==========================================================
# YOLO MODEL
# ==========================================================

MODEL_PATH = "model/yolo11n.onnx"

session_yolo = ort.InferenceSession(
    MODEL_PATH,
    providers=["CPUExecutionProvider"]
)

input_name = session_yolo.get_inputs()[0].name

PERSON_CLASS_ID = 0


# ==========================================================
# CAMERA
# ==========================================================

camera = None
camera_running = False

camera_lock = threading.Lock()


# ==========================================================
# COMPARTMENT DATA
# ==========================================================

compartment_name = "Not Configured"

total_capacity = 0

# Number of people currently INSIDE the compartment
occupancy_count = 0


# ==========================================================
# ADMIN LOGIN
# ==========================================================

ADMIN_USERNAME = "admin"
ADMIN_PASSWORD = "userRoot468"


# ==========================================================
# PEOPLE TRACKING
# ==========================================================

next_person_id = 1

tracked_people = {}

MAX_DISTANCE = 130

MAX_DISAPPEARED = 30


# ==========================================================
# ENTRANCE COUNTING LINE
# ==========================================================

# Camera resolution = 640 x 480
#
# Counting line is placed at 60% of image height.
#
# TOP = INSIDE
# BOTTOM = OUTSIDE
#
# BOTTOM -> TOP = ENTER
# TOP -> BOTTOM = EXIT

COUNT_LINE_RATIO = 0.60


# ==========================================================
# HOME
# ==========================================================

@app.route("/")
def home():

    return render_template("index.html")


# ==========================================================
# LOGIN
# ==========================================================

@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        username = request.form.get(
            "username",
            ""
        ).strip()

        password = request.form.get(
            "password",
            ""
        ).strip()

        if (
            username == ADMIN_USERNAME
            and
            password == ADMIN_PASSWORD
        ):

            session["logged_in"] = True

            return redirect(
                url_for("admin")
            )

        return render_template(
            "login.html",
            error="Invalid username or password"
        )

    return render_template("login.html")


# ==========================================================
# LOGOUT
# ==========================================================

@app.route("/logout")
def logout():

    session.clear()

    return redirect(
        url_for("home")
    )


# ==========================================================
# ADMIN DASHBOARD
# ==========================================================

@app.route("/admin")
def admin():

    if not session.get("logged_in"):

        return redirect(
            url_for("login")
        )

    return render_template(
        "admin.html",
        compartment_name=compartment_name,
        total_capacity=total_capacity
    )


# ==========================================================
# SAVE COMPARTMENT
# ==========================================================

@app.route(
    "/save_compartment",
    methods=["POST"]
)
def save_compartment():

    global compartment_name
    global total_capacity
    global occupancy_count

    if not session.get("logged_in"):

        return redirect(
            url_for("login")
        )

    name = request.form.get(
        "compartment_name",
        ""
    ).strip()

    capacity = request.form.get(
        "total_capacity",
        ""
    ).strip()


    # ------------------------------------------------------
    # NAME
    # ------------------------------------------------------

    if not name:

        return redirect(
            url_for(
                "admin",
                error="Please enter compartment name"
            )
        )


    # ------------------------------------------------------
    # CAPACITY
    # ------------------------------------------------------

    try:

        capacity = int(capacity)

    except ValueError:

        return redirect(
            url_for(
                "admin",
                error="Capacity must be a number"
            )
        )


    if capacity <= 0:

        return redirect(
            url_for(
                "admin",
                error="Capacity must be greater than zero"
            )
        )


    # ------------------------------------------------------
    # SAVE
    # ------------------------------------------------------

    compartment_name = name

    total_capacity = capacity

    # New compartment starts empty
    occupancy_count = 0

    reset_tracking()


    return redirect(
        url_for(
            "admin",
            saved="1"
        )
    )


# ==========================================================
# START CAMERA
# ==========================================================

@app.route("/start_camera")
def start_camera():

    global camera
    global camera_running

    with camera_lock:

        if (
            camera is not None
            and
            camera.isOpened()
        ):

            camera_running = True

            return jsonify({
                "status": "success",
                "message": "Camera already running"
            })


        # Windows camera
        camera = cv2.VideoCapture(
            0,
            cv2.CAP_DSHOW
        )


        # Fallback
        if not camera.isOpened():

            camera.release()

            camera = cv2.VideoCapture(0)


        if camera.isOpened():

            camera.set(
                cv2.CAP_PROP_FRAME_WIDTH,
                640
            )

            camera.set(
                cv2.CAP_PROP_FRAME_HEIGHT,
                480
            )

            camera_running = True

            reset_tracking()

            return jsonify({
                "status": "success",
                "message": "Camera started"
            })


        camera = None

        camera_running = False


        return jsonify({
            "status": "error",
            "message": "Camera could not be opened"
        }), 500


# ==========================================================
# STOP CAMERA
# ==========================================================

@app.route("/stop_camera")
def stop_camera():

    global camera
    global camera_running

    with camera_lock:

        camera_running = False

        if camera is not None:

            camera.release()

            camera = None


    reset_tracking()


    return jsonify({
        "status": "success",
        "message": "Camera stopped"
    })


# ==========================================================
# RESET TRACKING
# ==========================================================

def reset_tracking():

    global tracked_people
    global next_person_id

    tracked_people = {}

    next_person_id = 1


# ==========================================================
# DISTANCE
# ==========================================================

def distance(point1, point2):

    return math.sqrt(
        (
            point1[0] - point2[0]
        ) ** 2
        +
        (
            point1[1] - point2[1]
        ) ** 2
    )


# ==========================================================
# YOLO PERSON DETECTION
# ==========================================================

def detect_person_boxes(frame):

    original_height, original_width = frame.shape[:2]


    # ------------------------------------------------------
    # PREPROCESS
    # ------------------------------------------------------

    image = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    image = cv2.resize(
        image,
        (640, 640)
    )

    image = image.astype(
        np.float32
    ) / 255.0

    image = np.transpose(
        image,
        (2, 0, 1)
    )

    image = np.expand_dims(
        image,
        axis=0
    )


    # ------------------------------------------------------
    # YOLO
    # ------------------------------------------------------

    outputs = session_yolo.run(
        None,
        {
            input_name: image
        }
    )

    predictions = np.squeeze(
        outputs[0]
    )


    # ------------------------------------------------------
    # OUTPUT FORMAT
    # ------------------------------------------------------

    if predictions.ndim != 2:

        return []


    if predictions.shape[0] == 84:

        predictions = predictions.T

    elif predictions.shape[1] == 84:

        pass

    else:

        return []


    boxes = []

    confidences = []


    # ------------------------------------------------------
    # DETECTIONS
    # ------------------------------------------------------

    for detection in predictions:

        if len(detection) < 5:

            continue


        x = float(detection[0])
        y = float(detection[1])
        w = float(detection[2])
        h = float(detection[3])


        class_scores = detection[4:]


        if len(class_scores) == 0:

            continue


        class_id = int(
            np.argmax(class_scores)
        )

        confidence = float(
            class_scores[class_id]
        )


        # Person only
        if class_id != PERSON_CLASS_ID:

            continue


        # Confidence threshold
        if confidence < 0.50:

            continue


        # --------------------------------------------------
        # CONVERT TO CAMERA SIZE
        # --------------------------------------------------

        x1 = int(
            (x - w / 2)
            * original_width
            / 640
        )

        y1 = int(
            (y - h / 2)
            * original_height
            / 640
        )

        box_width = int(
            w
            * original_width
            / 640
        )

        box_height = int(
            h
            * original_height
            / 640
        )


        # --------------------------------------------------
        # LIMIT
        # --------------------------------------------------

        x1 = max(
            0,
            x1
        )

        y1 = max(
            0,
            y1
        )


        box_width = min(
            box_width,
            original_width - x1
        )

        box_height = min(
            box_height,
            original_height - y1
        )


        if box_width <= 0:

            continue

        if box_height <= 0:

            continue


        boxes.append(
            [
                x1,
                y1,
                box_width,
                box_height
            ]
        )

        confidences.append(
            confidence
        )


    # ------------------------------------------------------
    # NMS
    # ------------------------------------------------------

    if len(boxes) == 0:

        return []


    indexes = cv2.dnn.NMSBoxes(
        boxes,
        confidences,
        0.50,
        0.40
    )


    final_boxes = []


    if len(indexes) > 0:

        indexes = np.array(
            indexes
        ).flatten()


        for i in indexes:

            x1, y1, w, h = boxes[i]

            confidence = confidences[i]


            final_boxes.append(
                {
                    "box": [
                        x1,
                        y1,
                        w,
                        h
                    ],
                    "confidence": confidence
                }
            )


    return final_boxes


# ==========================================================
# TRACK PEOPLE AND COUNT ENTRANCE / EXIT
# ==========================================================

def update_people_tracking(detections, frame):

    global tracked_people
    global next_person_id
    global occupancy_count

    frame_height, frame_width = frame.shape[:2]

    # ------------------------------------------------------
    # COUNTING LINE
    # ------------------------------------------------------

    count_line_y = int(
        frame_height * COUNT_LINE_RATIO
    )

    # ------------------------------------------------------
    # CURRENT DETECTION CENTERS
    # ------------------------------------------------------

    current_centers = []
    current_boxes = []
    current_confidences = []

    for detection in detections:

        x, y, w, h = detection["box"]

        center_x = int(
            x + w / 2
        )

        center_y = int(
            y + h / 2
        )

        current_centers.append(
            (center_x, center_y)
        )

        current_boxes.append(
            detection["box"]
        )

        current_confidences.append(
            detection["confidence"]
        )


    # ------------------------------------------------------
    # MARK TRACKS AS NOT MATCHED
    # ------------------------------------------------------

    for person_id in tracked_people:

        tracked_people[person_id]["matched"] = False


    used_track_ids = set()


    # ------------------------------------------------------
    # MATCH DETECTIONS TO EXISTING TRACKS
    # ------------------------------------------------------

    for index, center in enumerate(
        current_centers
    ):

        best_id = None

        best_distance = MAX_DISTANCE


        for person_id, data in tracked_people.items():

            if person_id in used_track_ids:

                continue


            old_center = data["center"]

            velocity = data.get(
                "velocity",
                (0, 0)
            )


            predicted_center = (
                old_center[0] + velocity[0],
                old_center[1] + velocity[1]
            )


            d_predicted = distance(
                center,
                predicted_center
            )

            d_current = distance(
                center,
                old_center
            )


            d = min(
                d_predicted,
                d_current
            )


            if d < best_distance:

                best_distance = d

                best_id = person_id


        # --------------------------------------------------
        # EXISTING PERSON
        # --------------------------------------------------

        if best_id is not None:

            data = tracked_people[best_id]

            previous_center = data["center"]

            previous_y = previous_center[1]

            current_y = center[1]


            # Calculate motion
            data["velocity"] = (
                center[0] - previous_center[0],
                center[1] - previous_center[1]
            )


            previous_side = data["side"]


            if current_y < count_line_y:

                current_side = "inside"

            else:

                current_side = "outside"


            # --------------------------------------------------
            # ENTRY: OUTSIDE -> INSIDE
            # --------------------------------------------------

            if (
                previous_side == "outside"
                and
                current_side == "inside"
            ):

                if (
                    total_capacity <= 0
                    or
                    occupancy_count < total_capacity
                ):

                    occupancy_count += 1


            # --------------------------------------------------
            # EXIT: INSIDE -> OUTSIDE
            # --------------------------------------------------

            elif (
                previous_side == "inside"
                and
                current_side == "outside"
            ):

                if occupancy_count > 0:

                    occupancy_count -= 1


            # Update tracking
            data["side"] = current_side

            data["center"] = center

            data["box"] = current_boxes[index]

            data["confidence"] = current_confidences[index]

            data["disappeared"] = 0

            data["matched"] = True


            used_track_ids.add(
                best_id
            )


        # --------------------------------------------------
        # NEW PERSON
        # --------------------------------------------------

        else:

            person_id = next_person_id

            next_person_id += 1


            # Person is not counted immediately.
            # They must cross the counting line.

            initial_side = (
                "inside"
                if center[1] < count_line_y
                else "outside"
            )


            tracked_people[person_id] = {

                "center":
                    center,

                "previous_center":
                    center,

                "velocity":
                    (0, 0),

                "box":
                    current_boxes[index],

                "confidence":
                    current_confidences[index],

                "disappeared":
                    0,

                "matched":
                    True,

                "side":
                    initial_side
            }


            used_track_ids.add(
                person_id
            )


    # ------------------------------------------------------
    # UPDATE DISAPPEARED TRACKS
    # ------------------------------------------------------

    remove_ids = []


    for person_id, data in tracked_people.items():

        if not data["matched"]:

            data["disappeared"] += 1


            if (
                data["disappeared"]
                >
                MAX_DISAPPEARED
            ):

                remove_ids.append(
                    person_id
                )


    for person_id in remove_ids:

        del tracked_people[
            person_id
        ]


    # ------------------------------------------------------
    # DRAW COUNTING LINE
    # ------------------------------------------------------

    cv2.line(
        frame,
        (0, count_line_y),
        (frame_width, count_line_y),
        (255, 255, 0),
        2
    )


    cv2.putText(
        frame,
        "ENTRANCE / EXIT COUNTING LINE",
        (10, count_line_y - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 0),
        2
    )


    # ------------------------------------------------------
    # DRAW TRACKED PEOPLE
    # ------------------------------------------------------

    for person_id, data in tracked_people.items():

        if not data["matched"]:

            continue


        x, y, w, h = data["box"]

        x2 = x + w

        y2 = y + h


        cv2.rectangle(
            frame,
            (x, y),
            (x2, y2),
            (0, 255, 0),
            2
        )


        cv2.putText(
            frame,
            f"ID {person_id} - {data['side'].upper()}",
            (x, max(25, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 255, 0),
            2
        )


    # ------------------------------------------------------
    # SHOW CURRENT OCCUPANCY
    # ------------------------------------------------------

    cv2.putText(
        frame,
        f"INSIDE: {occupancy_count}",
        (10, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 0),
        2
    )


    return frame


# ==========================================================
# CAMERA VIDEO STREAM
# ==========================================================

def generate_frames():

    global camera
    global camera_running


    while camera_running:

        with camera_lock:

            if camera is None:

                break


            success, frame = camera.read()


        if not success:

            time.sleep(0.05)

            continue


        # --------------------------------------------------
        # YOLO DETECTION
        # --------------------------------------------------

        detections = detect_person_boxes(
            frame
        )


        # --------------------------------------------------
        # TRACK + COUNT
        # --------------------------------------------------

        frame = update_people_tracking(
            detections,
            frame
        )


        # --------------------------------------------------
        # JPEG
        # --------------------------------------------------

        success, buffer = cv2.imencode(
            ".jpg",
            frame
        )


        if not success:

            continue


        frame_bytes = buffer.tobytes()


        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            +
            frame_bytes
            +
            b"\r\n"
        )


# ==========================================================
# VIDEO FEED
# ==========================================================

@app.route("/video_feed")
def video_feed():

    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


# ==========================================================
# PERSON COUNT API
# ==========================================================

@app.route("/person_count")
def get_person_count():

    global occupancy_count
    global total_capacity


    available = (
        total_capacity
        -
        occupancy_count
    )


    if available < 0:

        available = 0


    if total_capacity <= 0:

        percentage = 0

        status = "NOT CONFIGURED"


    else:

        percentage = (
            occupancy_count
            /
            total_capacity
        ) * 100


        if occupancy_count >= total_capacity:

            status = "FULL"

        elif percentage >= 80:

            status = "LIMITED"

        else:

            status = "AVAILABLE"


    return jsonify({

        "compartment":
            compartment_name,

        "capacity":
            total_capacity,

        "people":
            occupancy_count,

        "available":
            available,

        "percentage":
            round(
                percentage,
                1
            ),

        "status":
            status

    })


# ==========================================================
# OPEN IRMAS IN MICROSOFT EDGE
# ==========================================================

def open_in_edge():

    url = "http://127.0.0.1:5000"


    # ------------------------------------------------------
    # TRY TO FIND MICROSOFT EDGE
    # ------------------------------------------------------

    edge_path = shutil.which(
        "msedge"
    )


    # ------------------------------------------------------
    # COMMON EDGE INSTALLATION PATHS
    # ------------------------------------------------------

    possible_paths = [

        os.path.expandvars(
            r"%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe"
        ),

        os.path.expandvars(
            r"%ProgramFiles%\Microsoft\Edge\Application\msedge.exe"
        ),

        os.path.expandvars(
            r"%LocalAppData%\Microsoft\Edge\Application\msedge.exe"
        )
    ]


    # ------------------------------------------------------
    # SEARCH FOR EDGE
    # ------------------------------------------------------

    if edge_path is None:

        for path in possible_paths:

            if os.path.exists(path):

                edge_path = path

                break


    # ------------------------------------------------------
    # OPEN EDGE
    # ------------------------------------------------------

    if edge_path:

        try:

            webbrowser.register(
                "edge",
                None,
                webbrowser.BackgroundBrowser(
                    edge_path
                )
            )


            webbrowser.get(
                "edge"
            ).open(
                url
            )


            print(
                "Microsoft Edge opened successfully."
            )


        except Exception as e:

            print(
                f"Could not open Edge automatically: {e}"
            )

            print(
                f"Open manually: {url}"
            )


    else:

        print(
            "Microsoft Edge executable was not found."
        )

        print(
            f"Open manually: {url}"
        )


# ==========================================================
# RUN SERVER
# ==========================================================

if __name__ == "__main__":

    print()

    print(
        "======================================"
    )

    print(
        "           IRMAS SERVER"
    )

    print(
        "======================================"
    )

    print(
        "IRMAS URL:"
    )

    print(
        "http://127.0.0.1:5000"
    )

    print(
        "======================================"
    )

    print()


    # ------------------------------------------------------
    # OPEN MICROSOFT EDGE
    # ------------------------------------------------------

    threading.Timer(
        1.5,
        open_in_edge
    ).start()


    # ------------------------------------------------------
    # START FLASK
    # ------------------------------------------------------

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        threaded=True
    )