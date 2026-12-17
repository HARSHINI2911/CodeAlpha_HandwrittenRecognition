# CodeAlpha_HandwrittenRecognition

Completed as part of the **CodeAlpha Machine Learning Internship** (Task 3: Handwritten Character Recognition).

**InkSense** recognizes handwritten digits with a Convolutional Neural Network. You can draw a digit in the app and watch the model guess it live.

## Live Demo
[Try InkSense](YOUR_APP_LINK)

## What it does
- Trains a CNN on the MNIST dataset (60,000 training and 10,000 test images)
- Uses data augmentation (random shifts, rotations, zoom) so it handles messy handwriting
- Reaches **98.90% test accuracy**
- Evaluates with a confusion matrix and per-digit precision, recall and F1
- Draw-on-canvas Streamlit app with live prediction and probability chart

## Model
Conv2D(32) → MaxPool → Conv2D(64) → MaxPool → Flatten → Dropout → Dense(128) → Softmax(10)

## Results
- Test accuracy: 98.90%
- Most confused pairs: 7 predicted as 2 (15 times), 9 as 4 (9 times), 9 as 5 (7 times)

![Confusion matrix](confusion_matrix.png)
![Sample predictions](sample_predictions.png)

## Files
- `handwritten_recognition.ipynb`: full notebook
- `app.py`: Streamlit app
- `inksense_weights.npz`: trained model weights

## Tech stack
Python, TensorFlow/Keras, NumPy, Streamlit

*Built for learning purposes.*
