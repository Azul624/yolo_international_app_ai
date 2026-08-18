# YOLO Streamlit Object Detector

A Streamlit application that uses Ultralytics YOLO to detect objects in uploaded images.

## Features

- Upload JPG, JPEG, PNG, or WebP images
- YOLO object detection
- Adjustable confidence threshold
- Adjustable IoU threshold
- Bounding boxes with class names and confidence
- Total number of detected objects
- Number of different object types
- Count of each object type
- Most common object type
- Object-count bar chart
- Individual detection table
- Download annotated image
- Download object summary as CSV
- YOLO model selection

## 1. Create a virtual environment

### Windows

```powershell
python -m venv .venv
.venv\Scripts\activate
```

### Linux/macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 2. Install dependencies

```bash
pip install -r requirements.txt
```

## 3. Run the application

```bash
streamlit run app.py
```

The browser will open the Streamlit application.

## How the calculation works

If YOLO detects:

- 3 persons
- 2 cars
- 1 dog

Then:

- Total Objects = 6
- Different Types = 3
- Person = 3
- Car = 2
- Dog = 1
- Most Common Type = Person

The app obtains these values directly from the YOLO detection boxes.

## Model selection

The sidebar supports several YOLO model sizes. Smaller models are normally faster, while larger models generally provide stronger detection quality at higher computational cost.

The selected `.pt` model is downloaded automatically by Ultralytics when it is first used.

## Recommended starting configuration

For a normal laptop:

- Model: `yolo26n.pt`
- Confidence: `0.25`
- IoU: `0.45`

If your installed Ultralytics version does not provide the selected model name, replace it with a model supported by your installed version, such as the current small/nano detection model available in the Ultralytics release.

## Project structure

```text
yolo_streamlit_detector/
├── app.py
├── requirements.txt
└── README.md
```
