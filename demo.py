import cv2
import numpy as np
from ultralytics import YOLO

# ------------------------------------
# Load YOLOv8 FACE model
# ------------------------------------
model = YOLO(r"src\yolo_face_detection_model\yolov8n-face.pt")  # download it from yolo face detection github

# ------------------------------------
# RTSP Stream Configuration
# ------------------------------------
video_path = r"-------"
cap = cv2.VideoCapture(video_path)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

if not cap.isOpened():
    print("Error: Cannot connect to RTSP stream")
    exit()

print("Connected to RTSP stream. Press 'q' to quit")

frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Failed to grab frame")
        break

    frame_count += 1
    frame_resized = cv2.resize(frame, (1280, 720))
    
    # Perform face detection WITH TRACKING in single call
    results = model.track(
        frame_resized, 
        conf=0.5, 
        persist=True, 
        tracker="bytetrack.yaml",
        verbose=False
    )
    
    result = results[0]
    
    # Draw results from tracker
    if result.boxes is not None and result.boxes.id is not None:
        boxes = result.boxes.xyxy.cpu().numpy()
        confidences = result.boxes.conf.cpu().numpy()
        track_ids = result.boxes.id.cpu().numpy().astype(int)
        
        for box, conf, track_id in zip(boxes, confidences, track_ids):
            x1, y1, x2, y2 = map(int, box)
            
            # Draw bounding box
            cv2.rectangle(frame_resized, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw label
            label = f"ID {track_id} ({conf:.2f})"
            cv2.putText(frame_resized, label, (x1, y1-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    # Display frame info
    num_faces = len(result.boxes) if result.boxes is not None else 0
    cv2.putText(frame_resized, f"Frame: {frame_count} | Faces: {num_faces}", 
               (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    cv2.imshow("Face Detection & Tracking - RTSP", frame_resized)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
