Real-time Face Mask Detection
This project uses a deep learning model to detect whether a person is wearing a face mask in real-time from a webcam feed. The model is built using TensorFlow/Keras and OpenCV.

Features
Real-time Detection: Uses OpenCV to process live video from a webcam.

High Accuracy: Leverages the MobileNetV2 architecture via transfer learning for robust classification.

Clear Visual Feedback: Draws colored bounding boxes and labels ("Mask" or "No Mask") with confidence scores around detected faces.

Tech Stack
Python

TensorFlow / Keras

OpenCV

Scikit-learn

NumPy

Matplotlib

Setup & Installation
Follow these steps to set up and run the project.

Clone the repository:

git clone [https://github.com/your-username/mask-detection.git](https://github.com/your-username/mask-detection.git)
cd mask-detection

Create a virtual environment (recommended):

# For macOS/Linux
python3 -m venv venv
source venv/bin/activate

# For Windows
python -m venv venv
venv\Scripts\activate

Install the dependencies:

pip install -r requirements.txt

Download the Dataset:

Download the face mask dataset from Kaggle: Face Mask Detection Dataset

Extract the downloaded .zip file.

Place the resulting data folder (which contains the with_mask and without_mask subdirectories) directly into your project's main directory.

Update the DATASET_PATH variable in train_mask_detector.py to point to this data folder.

Download the Face Detector Model:

This project uses a pre-trained Caffe model for initial face detection. You need to download two files. You can often find them by searching for deploy.prototxt and res10_300x300_ssd_iter_140000.caffemodel.

Create a new folder in your project directory named face_detector.

Place both downloaded files (deploy.prototxt and res10_300x300_ssd_iter_140000.caffemodel) inside this face_detector folder.

Update the PROTOTXT_PATH and WEIGHTS_PATH variables in detect_mask_video.py to point to these files.

Usage
1. Train the Mask Classifier Model
Run the training script from your terminal. This will process the dataset, train the custom classifier using transfer learning, and save the model as mask_detector.h5. It will also generate a plot.png file showing the training accuracy.

python train_mask_detector.py

2. Run the Real-time Detector
Once the mask_detector.h5 model is created, run the video detection script. This will access your webcam and begin performing real-time mask detection.

python detect_mask_video.py

Press the 'q' key on your keyboard to stop the video stream and exit the program.