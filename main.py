import os
import pickle
import cv2
import mediapipe as mp
import numpy as np
from sklearn.neighbors import KNeighborsClassifier

MODEL_PATH = "model.pkl"
IMAGES_DIR = "./images/"
IMAGE_DISPLAY_SIZE = 400

def load_class_images(directory=IMAGES_DIR, size=IMAGE_DISPLAY_SIZE):
    images = {}
    for i in range(10):
        path = os.path.join(directory, f"img{i}.png")
        if os.path.exists(path):
            img = cv2.imread(path)
            if img is not None:
                images[i] = cv2.resize(img, (size, size))
    if images:
        print(f"Loaded images for classes: {sorted(images.keys())}")
    else:
        print(f"No imgN.png files found in '{directory}' — predictions will only print.")
    return images

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5,
)


def extract_features(hand_landmarks):
    pts = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark])
    pts -= pts[0]
    scale = np.max(np.linalg.norm(pts, axis=1))
    if scale > 0:
        pts /= scale
    return pts.flatten()

def fit_classifier(X, y):
    if len(set(y)) < 2:
        return None
    k = min(3, len(X))
    clf = KNeighborsClassifier(n_neighbors=k)
    clf.fit(X, y)
    return clf


def load_data(path=MODEL_PATH):
    if not os.path.exists(path):
        return [], []
    try:
        with open(path, "rb") as f:
            data = pickle.load(f)
        print(f"Loaded {len(data['X'])} samples from {path}")
        return data["X"], data["y"]
    except Exception as e:
        print(f"Could not load {path}: {e}")
        return [], []


class_images = load_class_images()
X_train, y_train = load_data()
classifier = fit_classifier(X_train, y_train)
predict_mode = classifier is not None
last_pred = None

cap = cv2.VideoCapture(0)
cv2.namedWindow("Meow Recognition", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Meow Recognition", 40, 40)

while True:
    ok, frame = cap.read()
    if not ok:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    features = None
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
            )
            features = extract_features(hand_landmarks)

    if features is not None:
        pred = int(classifier.predict([features])[0])
        if pred != last_pred:
            print(f"Prediction: {pred}")
            last_pred = pred
            if pred in class_images:
                cv2.imshow("Predicted Meow", class_images[pred])

    classes = sorted(set(y_train))
    counts = ", ".join(f"{c}:{y_train.count(c)}" for c in classes) or "none"
    if features is None:
        cv2.putText(frame, "No Meow detected", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.destroyWindow('Predicted Meow')

    cv2.imshow("Meow Recognition", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == 0xFF:
        continue
    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
hands.close()