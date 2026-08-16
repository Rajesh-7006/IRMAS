import cv2
import numpy as np
import onnxruntime as ort

MODEL_PATH = "model/yolo11n.onnx"

# Load YOLO ONNX model
session = ort.InferenceSession(
    MODEL_PATH,
    providers=["CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name

print("YOLO model loaded successfully")
print("Input:", input_name)

# Open laptop camera
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("ERROR: Camera could not be opened.")
    exit()

print("Camera opened.")
print("Press Q to quit.")

while True:

    ret, frame = camera.read()

    if not ret:
        print("Could not read camera frame.")
        break

    # Original camera size
    height, width = frame.shape[:2]

    # Convert BGR -> RGB
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Resize to YOLO input size
    image = cv2.resize(image, (640, 640))

    # Convert to float32
    image = image.astype(np.float32) / 255.0

    # HWC -> CHW
    image = np.transpose(image, (2, 0, 1))

    # Add batch dimension
    image = np.expand_dims(image, axis=0)

    # Run YOLO
    output = session.run(None, {input_name: image})

    # Display camera
    cv2.putText(
        frame,
        "IRMAS - AI Camera",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        "AI Model: YOLO11n ONNX",
        (20, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.imshow("IRMAS - Camera", frame)

    # Press Q to quit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()