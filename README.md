# Animal Species Classification Using Transfer Learning

## Project Overview
An image classification application that identifies 22 animal species using Deep Learning and Transfer Learning.

## Technologies Used
- Python
- TensorFlow and Keras
- MobileNetV2
- Streamlit
- NumPy
- Pillow

## Features
- Upload an animal image
- Predict the animal species
- Display prediction confidence
- Simple and user-friendly interface

## Model Details
- Model: MobileNetV2
- Technique: Transfer Learning
- Number of Classes: 22

## Animal Categories
Bear, Butterfly, Camel, Cat, Cheetah, Chicken, Cow, Deer, Dog, Elephant, Fox, Giraffe, Horse, Jaguar, Kangaroo, Koala, Leopard, Panda, Sheep, Spider, Squirrel, Wolf.

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## Project Files
- `app.py` – Streamlit application
- `animal_classifier_22.keras` – Trained model
- `class_names_22.json` – Class labels
- `requirements.txt` – Required Python packages