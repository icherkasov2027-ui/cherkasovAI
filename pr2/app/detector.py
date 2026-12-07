import time
from PIL import Image
from ultralytics import YOLO

# Загружаем модель один раз при запуске приложения[cite: 1, 2, 3]
MODEL = YOLO("yolov8n.pt")


def detect_objects(image: Image.Image, conf_threshold: float = 0.25):
    start_time = time.time()

    # Выполняем инференс[cite: 1, 2]
    results = MODEL(image, conf=conf_threshold)

    inference_time = time.time() - start_time

    predictions = []
    for result in results:
        boxes = result.boxes
        for box in boxes:
            cls_id = int(box.cls[0].item())
            class_name = MODEL.names[cls_id]
            confidence = float(box.conf[0].item())

            xyxy = box.xyxy[0].tolist()

            predictions.append({
                "class_name": class_name,
                "confidence": round(confidence, 4),
                "box": [round(coord, 2) for coord in xyxy]
            })

    return {
        "predictions": predictions,
        "count": len(predictions),
        "inference_time_seconds": round(inference_time, 4)
    }