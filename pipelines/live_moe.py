import cv2
import numpy as np
import tensorflow as tf

# -----------------------------
# LOAD MODELS
# -----------------------------
def load_model(path):
    interpreter = tf.lite.Interpreter(model_path=path)
    interpreter.allocate_tensors()
    return interpreter

kitchen_model = load_model("models/experts/kitchen_pretrained/kitchen_pretrained.tflite")
display_model = load_model("models/experts/display_pretrained/display_pretrained.tflite")
climate_model = load_model("models/experts/climate/climate.tflite")

COCO_CLASSES = {
    62: "TV",
    72: "refrigerator",
    78: "microwave",
    79: "oven",
}

KITCHEN_ALLOWED = [72, 78, 79]
DISPLAY_ALLOWED = [62]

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
# ROUTER (MINIMAL MoE)
# -----------------------------
def route(frame_count):
    if frame_count % 60 < 20:
        return "kitchen"
    elif frame_count % 60 < 40:
        return "display"
    else:
        return "climate"

# -----------------------------
# INFERENCE
# -----------------------------
def infer(model, input_data):
    signatures = model.get_signature_list()
    if "serving_default" in signatures:
        runner = model.get_signature_runner("serving_default")
        outputs = runner(input_tensor=input_data)
        return (
            outputs["detection_boxes"][0],
            outputs["detection_classes"][0],
            outputs["detection_scores"][0],
        )

    input_details = model.get_input_details()
    output_details = model.get_output_details()

    model.set_tensor(input_details[0]['index'], input_data)
    model.invoke()

    boxes = model.get_tensor(output_details[0]['index'])[0]
    classes = model.get_tensor(output_details[1]['index'])[0]
    scores = model.get_tensor(output_details[2]['index'])[0]

    return boxes, classes, scores

# -----------------------------
# DRAW
# -----------------------------
def draw(frame, boxes, classes, scores, labels=None, allowed=None, default_label=None, threshold=0.4):
    h, w, _ = frame.shape

    for i in range(len(scores)):
        class_id = int(classes[i])

        if scores[i] > threshold and (allowed is None or class_id in allowed):
            y1, x1, y2, x2 = boxes[i]
            label = labels.get(class_id, default_label) if labels else default_label

            x1, x2 = int(x1*w), int(x2*w)
            y1, y2 = int(y1*h), int(y2*h)

            cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)
            cv2.putText(frame, f"{label} {scores[i]:.2f}",
                        (x1, y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (0,255,0), 2)

    return frame

# -----------------------------
# MAIN LOOP
# -----------------------------
cap = cv2.VideoCapture(0)
frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    expert = route(frame_count)

    if expert == "kitchen":
        input_data = preprocess(frame, kitchen_model)
        boxes, classes, scores = infer(kitchen_model, input_data)
        frame = draw(frame, boxes, classes, scores, COCO_CLASSES, KITCHEN_ALLOWED, "kitchen")
    elif expert == "display":
        input_data = preprocess(frame, display_model)
        boxes, classes, scores = infer(display_model, input_data)
        frame = draw(frame, boxes, classes, scores, COCO_CLASSES, DISPLAY_ALLOWED, "display")
    else:
        input_data = preprocess(frame, climate_model)
        boxes, classes, scores = infer(climate_model, input_data)
        frame = draw(frame, boxes, classes, scores, default_label=expert)

    cv2.imshow("MoE System", frame)

    frame_count += 1

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
