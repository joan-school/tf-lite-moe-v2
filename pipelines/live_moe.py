import cv2
import numpy as np
import threading
import time
import tensorflow as tf

# -----------------------------
# LOAD MODELS
# -----------------------------
def load_model(path):
    interpreter = tf.lite.Interpreter(model_path=path)
    interpreter.allocate_tensors()
    return interpreter

MODEL_PATHS = {
    "kitchen": "models/experts/kitchen_pretrained/kitchen_pretrained.tflite",
    "display": "models/experts/display_pretrained/display_pretrained.tflite",
    "climate": "models/experts/climate/climate_v2.tflite",
}

kitchen_model = load_model(MODEL_PATHS["kitchen"])
display_model = load_model(MODEL_PATHS["display"])
climate_model = load_model(MODEL_PATHS["climate"])

CLASS_NAMES = {
    0: "AC",
    1: "AC",
    63: "TV",
    69: "microwave",
    73: "refrigerator",
}

ALLOWED_CLASSES = {
    "climate": {0, 1},
    "display": {63},
    "kitchen": {69, 73},
}

MODELS = {
    "kitchen": kitchen_model,
    "display": display_model,
    "climate": climate_model,
}

INFERENCE_INTERVAL = 3
CAMERA_WIDTH = 424
CAMERA_HEIGHT = 240
SCORE_THRESHOLD = 0.3
DEBUG_RAW_OUTPUTS = False

# -----------------------------
# PREPROCESS
# -----------------------------
def preprocess(frame, model):
    input_details = model.get_input_details()
    img = cv2.resize(frame, (320, 320))
    img = np.expand_dims(img, axis=0)

    if input_details[0]['dtype'] == np.float32:
        img = img.astype(np.float32) / 255.0
    else:
        img = img.astype(np.uint8)

    return img

# -----------------------------
# ROUTER
# -----------------------------
class SimpleRouter:
    def __init__(self):
        self.last_expert = "kitchen"
        self.pending_expert = "kitchen"
        self.pending_count = 0

    def route(self, frame):
        small = cv2.resize(frame, (64, 64))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        brightness = np.mean(small)
        edges = cv2.Canny(gray, 50, 150).mean()
        blue_ratio = np.mean(small[:, :, 0]) / (brightness + 1e-5)

        if edges > 20:
            expert = "display"
        elif blue_ratio > 1.1:
            expert = "climate"
        else:
            expert = "kitchen"

        if expert == self.last_expert:
            self.pending_expert = expert
            self.pending_count = 0
            return self.last_expert

        if expert == self.pending_expert:
            self.pending_count += 1
        else:
            self.pending_expert = expert
            self.pending_count = 1

        if self.pending_count >= 2:
            self.last_expert = expert
            self.pending_count = 0

        return self.last_expert


router = SimpleRouter()


def run_expert(frame, expert):
    model = MODELS[expert]
    input_data = preprocess(frame, model)
    boxes, classes, scores = infer(model, input_data)

    if DEBUG_RAW_OUTPUTS:
        print(f"expert: {expert}")
        print("scores:", np.round(scores[:10], 3))
        print("classes:", classes[:10].astype(int))

    return boxes, classes, scores


def route(frame):
    return router.route(frame)

# -----------------------------
# INFERENCE
# -----------------------------
def infer(model, input_data):
    signatures = model.get_signature_list()
    if "serving_default" in signatures:
        signature = signatures["serving_default"]
        input_name = signature["inputs"][0]
        runner = model.get_signature_runner("serving_default")
        outputs = runner(**{input_name: input_data})

        if "detection_boxes" in outputs:
            return (
                outputs["detection_boxes"][0],
                outputs["detection_classes"][0],
                outputs["detection_scores"][0],
            )

        output_values = [np.squeeze(output, axis=0) for output in outputs.values()]
        boxes = next(output for output in output_values if output.ndim == 2 and output.shape[-1] == 4)
        vectors = [output for output in output_values if output.ndim == 1 and output.shape[0] != 1]
        scores = next(
            output
            for output in vectors
            if np.issubdtype(output.dtype, np.floating) and np.nanmax(output) <= 1.0
        )
        classes = next((output for output in vectors if output is not scores), np.zeros_like(scores))
        return (
            boxes,
            classes,
            scores,
        )

    input_details = model.get_input_details()
    output_details = model.get_output_details()

    model.set_tensor(input_details[0]['index'], input_data)
    model.invoke()

    outputs = [model.get_tensor(detail['index'])[0] for detail in output_details]
    boxes = next(output for output in outputs if output.ndim == 2 and output.shape[-1] == 4)
    vectors = [output for output in outputs if output.ndim == 1 and output.shape[0] != 1]
    scores = next(output for output in vectors if np.issubdtype(output.dtype, np.floating) and np.nanmax(output) <= 1.0)
    classes = next((output for output in vectors if output is not scores), np.zeros_like(scores))

    return boxes, classes, scores

# -----------------------------
# POSTPROCESS + DRAW
# -----------------------------
def filter_detections(boxes, classes, scores, expert, threshold=SCORE_THRESHOLD):
    allowed = ALLOWED_CLASSES[expert]
    filtered = []

    for i in range(len(scores)):
        class_id = int(classes[i])
        score = float(scores[i])

        if score < threshold:
            continue

        if class_id not in allowed:
            continue

        filtered.append((boxes[i], class_id, score))

    return filtered


def draw_detections(frame, detections):
    h, w, _ = frame.shape

    for box, class_id, score in detections:
        y1, x1, y2, x2 = box

        x1, x2 = int(x1 * w), int(x2 * w)
        y1, y2 = int(y1 * h), int(y2 * h)
        label = CLASS_NAMES.get(class_id, str(class_id))

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame,
                    f"{label} {score:.2f}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 0), 2)

    return frame

# -----------------------------
# MAIN LOOP
# -----------------------------
latest_frame = None
latest_frame_id = -1
latest_detection = None
state_lock = threading.Lock()
stop_event = threading.Event()


def inference_worker():
    global latest_detection

    processed_frame_id = -1

    while not stop_event.is_set():
        with state_lock:
            if latest_frame is None or latest_frame_id == processed_frame_id:
                frame = None
                frame_id = latest_frame_id
            else:
                frame = latest_frame.copy()
                frame_id = latest_frame_id

        if frame is None:
            time.sleep(0.01)
            continue

        expert = route(frame)
        boxes, classes, scores = run_expert(frame, expert)
        detections = filter_detections(boxes, classes, scores, expert)

        with state_lock:
            latest_detection = expert, detections
            processed_frame_id = frame_id


cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

frame_count = 0
worker = threading.Thread(target=inference_worker, daemon=True)
worker.start()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    if frame_count % INFERENCE_INTERVAL == 0:
        with state_lock:
            latest_frame = frame.copy()
            latest_frame_id = frame_count

    with state_lock:
        detection = latest_detection

    if detection is None:
        cv2.putText(frame, "warming up detector",
                    (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 255), 2)
    else:
        expert, detections = detection
        frame = draw_detections(frame, detections)

        cv2.putText(frame, f"expert: {expert}",
                    (10, 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 255), 2)

    cv2.imshow("MoE System", frame)

    frame_count += 1

    if cv2.waitKey(1) & 0xFF == 27:
        break

stop_event.set()
worker.join(timeout=1.0)
cap.release()
cv2.destroyAllWindows()
