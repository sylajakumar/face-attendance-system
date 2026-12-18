# Face Recognition Attendance System

A small educational project that uses Python and OpenCV to recognize enrolled faces and record attendance locally.

## How it works

1. Capture face images with the webcam.
2. Train an LBPH face recognition model.
3. Recognize a face from the webcam and save its name, date, and time in a CSV file.

## Requirements

- Python 3.14
- OpenCV contrib
- NumPy

Install the packages:

```bash
python3.14 -m pip install opencv-contrib-python numpy
