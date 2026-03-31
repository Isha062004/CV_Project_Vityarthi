# AI-Powered Workplace Occupancy & Safety Monitor
# Developed for Computer Vision BYOP Capstone Project

from imutils.video import VideoStream, FPS
import numpy as np
import argparse
import imutils
import time
import cv2
import os
import sys

def check_models(prototxt, model):
    if not os.path.exists(prototxt) or not os.path.exists(model):
        print("[ERROR] Model files missing!")
        print("[INFO] Attempting to download models automatically...")
        try:
            import download_models
            # Re-check after import/execution if download_models has a main or does its work on import
            # In our case, download_models.py has a __name__ == "__main__" block.
            # Let's just run it via subprocess to be safe.
            import subprocess
            subprocess.run([sys.executable, "download_models.py"], check=True)
        except Exception as e:
            print(f"[ERROR] Could not download models: {e}")
            print("[HELP] Please run 'python download_models.py' manually.")
            sys.exit(1)

def main():
    # Construct the argument parse and parse the arguments
    ap = argparse.ArgumentParser()
    ap.add_argument("-p", "--prototxt", default="MobileNetSSD_deploy.prototxt.txt",
        help="path to Caffe 'deploy' prototxt file")
    ap.add_argument("-m", "--model", default="MobileNetSSD_deploy.caffemodel",
        help="path to Caffe pre-trained model")
    ap.add_argument("-i", "--input", default=0,
        help="path to input video file or camera index (default 0)")
    ap.add_argument("-c", "--confidence", type=float, default=0.4,
        help="minimum probability to filter weak predictions")
    args = vars(ap.parse_args())

    # Ensure models are present
    check_models(args["prototxt"], args["model"])

    # Initialize the list of class labels MobileNet SSD was trained to detect
    CLASSES = ["background", "aeroplane", "bicycle", "bird", "boat",
               "bottle", "bus", "car", "cat", "chair", "cow", "diningtable",
               "dog", "horse", "motorbike", "person", "pottedplant", "sheep",
               "sofa", "train", "tvmonitor"]
    
    # Assign professional colors (Blue for people, Green for others)
    COLORS = np.random.uniform(0, 255, size=(len(CLASSES), 3))
    PERSON_COLOR = (255, 100, 0) # Professional Blue/Cyan
    OTHER_COLOR = (100, 255, 100) # Soft Green

    # Load serialized model
    print("[INFO] Loading AI model...")
    net = cv2.dnn.readNetFromCaffe(args["prototxt"], args["model"])

    # Initialize video stream
    print("[INFO] Starting video stream...")
    input_src = args["input"]
    try:
        input_src = int(input_src)
    except ValueError:
        pass

    if isinstance(input_src, int):
        vs = VideoStream(src=input_src).start()
        time.sleep(2.0) # warm up
    else:
        vs = cv2.VideoCapture(input_src)

    fps = FPS().start()

    print("[INFO] Press 'q' to quit. Monitor active.")

    while True:
        # Grab frame and resize
        if isinstance(vs, VideoStream):
            frame = vs.read()
        else:
            grabbed, frame = vs.read()
            if not grabbed:
                break
        
        if frame is None:
            break

        frame = imutils.resize(frame, width=800)
        (h, w) = frame.shape[:2]

        # Convert frame to blob
        blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 0.007843, (300, 300), 127.5)

        # Pass through network
        net.setInput(blob)
        detections = net.forward()

        person_count = 0

        # Loop over detections
        for i in np.arange(0, detections.shape[2]):
            confidence = detections[0, 0, i, 2]

            if confidence > args["confidence"]:
                idx = int(detections[0, 0, i, 1])
                label_text = CLASSES[idx]

                # Focus specifically on People for Workplace Safety
                if label_text == "person":
                    person_count += 1
                    box_color = PERSON_COLOR
                else:
                    box_color = OTHER_COLOR

                # Compute bounding box
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                (startX, startY, endX, endY) = box.astype("int")

                # Draw bounding box and label
                cv2.rectangle(frame, (startX, startY), (endX, endY), box_color, 2)
                y = startY - 15 if startY - 15 > 15 else startY + 15
                content = f"{label_text}: {confidence*100:.1f}%"
                cv2.putText(frame, content, (startX, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, box_color, 2)

        # Draw HUD (Occupancy Counter)
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (250, 80), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

        cv2.putText(frame, "Workplace Monitor", (10, 25), cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 1)
        status_color = (0, 255, 0) if person_count > 0 else (200, 200, 200)
        cv2.putText(frame, f"Occupancy: {person_count}", (10, 55), cv2.FONT_HERSHEY_DUPLEX, 0.8, status_color, 2)

        # Show frame
        cv2.imshow("Safety Monitor Interface", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        fps.update()

    # Cleanup
    fps.stop()
    print(f"[INFO] Elapsed time: {fps.elapsed():.2f}s")
    print(f"[INFO] Approx. FPS: {fps.fps():.2f}")

    cv2.destroyAllWindows()
    if isinstance(vs, VideoStream):
        vs.stop()
    else:
        vs.release()

if __name__ == "__main__":
    main()