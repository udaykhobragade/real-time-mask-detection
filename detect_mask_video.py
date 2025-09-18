# detect_mask_video.py
# This script uses your webcam to detect faces and determine if they are wearing a mask.
# It uses the model trained by train_mask_detector.py.

# Import necessary packages
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.models import load_model
import numpy as np
import cv2
import os

def detect_and_predict_mask(frame, faceNet, maskNet):
    """
    Detects faces in a frame and predicts if they are wearing a mask.
    Args:
        frame: The video frame to process.
        faceNet: The pre-trained face detection model.
        maskNet: Our custom-trained mask detection model.
    Returns:
        A tuple of (locations, predictions).
        - locations: A list of bounding box coordinates for detected faces.
        - predictions: A list of probabilities for 'mask' and 'without_mask'.
    """
    # Grab the dimensions of the frame and then construct a blob from it
    (h, w) = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1.0, (224, 224), (104.0, 177.0, 123.0))

    # Pass the blob through the network and obtain the face detections
    faceNet.setInput(blob)
    detections = faceNet.forward()

    # Initialize our list of faces, their corresponding locations, and the list of predictions
    faces = []
    locs = []
    preds = []

    # Loop over the detections
    for i in range(0, detections.shape[2]):
        # Extract the confidence (i.e., probability) associated with the detection
        confidence = detections[0, 0, i, 2]

        # Filter out weak detections by ensuring the confidence is greater than the minimum
        if confidence > 0.5:
            # Compute the (x, y)-coordinates of the bounding box for the object
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (startX, startY, endX, endY) = box.astype("int")

            # Ensure the bounding boxes fall within the dimensions of the frame
            (startX, startY) = (max(0, startX), max(0, startY))
            (endX, endY) = (min(w - 1, endX), min(h - 1, endY))

            # Extract the face ROI, convert it from BGR to RGB channel ordering,
            # resize it to 224x224, and preprocess it
            face = frame[startY:endY, startX:endX]
            face = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            face = cv2.resize(face, (224, 224))
            face = img_to_array(face)
            face = preprocess_input(face)

            # Add the face and bounding boxes to their respective lists
            faces.append(face)
            locs.append((startX, startY, endX, endY))

    # Only make a predictions if at least one face was detected
    if len(faces) > 0:
        # For faster inference we'll make batch predictions on *all* faces at the same time
        faces = np.array(faces, dtype="float32")
        preds = maskNet.predict(faces, batch_size=32)

    # Return a 2-tuple of the face locations and their corresponding predictions
    return (locs, preds)

# --- Configuration ---
# IMPORTANT: Update these paths to where the face detector models are stored
PROTOTXT_PATH = "C:/face mask detector project/face_detector/deploy.prototxt"
WEIGHTS_PATH = "C:/face mask detector project/face_detector/res10_300x300_ssd_iter_140000.caffemodel"
MODEL_PATH = "mask_detector.h5" # Path to our trained model

# --- Initialization ---
print("[INFO] Loading face detector model...")
faceNet = cv2.dnn.readNet(PROTOTXT_PATH, WEIGHTS_PATH)

print("[INFO] Loading face mask detector model...")
maskNet = load_model(MODEL_PATH)

print("[INFO] Starting video stream...")
# Use 0 for built-in webcam, or provide a path to a video file
vs = cv2.VideoCapture(0)

# --- Real-time Detection Loop ---
while True:
    # Grab the frame from the video stream and resize it
    ret, frame = vs.read()
    if not ret:
        break
    frame = cv2.resize(frame, (800, 600))

    # Detect faces in the frame and determine if they are wearing a face mask or not
    (locs, preds) = detect_and_predict_mask(frame, faceNet, maskNet)

    # Loop over the detected face locations and their corresponding predictions
    for (box, pred) in zip(locs, preds):
        (startX, startY, endX, endY) = box
        (mask, withoutMask) = pred

        # Determine the class label and color we'll use to draw the bounding box and text
        label = "Mask" if mask > withoutMask else "No Mask"
        color = (0, 255, 0) if label == "Mask" else (0, 0, 255)

        # Include the probability in the label
        label = f"{label}: {max(mask, withoutMask) * 100:.2f}%"

        # Display the label and bounding box rectangle on the output frame
        cv2.putText(frame, label, (startX, startY - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)
        cv2.rectangle(frame, (startX, startY), (endX, endY), color, 2)

    # Show the output frame
    cv2.imshow("Frame", frame)
    key = cv2.waitKey(1) & 0xFF

    # If the `q` key was pressed, break from the loop
    if key == ord("q"):
        break

# --- Cleanup ---
cv2.destroyAllWindows()
vs.release()

