import cv2
from ultralytics import YOLO


model = YOLO('yolov8n.pt')


video_path = '/home/kritika/Downloads/samplevideo.mp4'


cap = cv2.VideoCapture(video_path) 

if not cap.isOpened():
    print("Error: Could not open video source.")
    exit()


if video_path != 0:
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    out = cv2.VideoWriter('output.avi', cv2.VideoWriter_fourcc(*'MJPG'), fps, (frame_width, frame_height))


while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

   
    results = model(frame)


    annotated_frame = results[0].plot()

   
    if video_path != 0:
        out.write(annotated_frame)

    cv2.imshow("Video/Webcam Object Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
if video_path != 0:
    out.release()
cv2.destroyAllWindows()

