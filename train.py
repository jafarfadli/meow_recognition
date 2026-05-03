import os
import pickle
import cv2
import mediapipe as mp
import numpy as np
from sklearn.neighbors import KNeighborsClassifier

MODEL_PATH = "model.pkl"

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


def save_data(X, y, path=MODEL_PATH):
    with open(path, "wb") as f:
        pickle.dump({"X": X, "y": y}, f)
    print(f"Saved {len(X)} samples to {path}")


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


X_train, y_train = load_data()
classifier = fit_classifier(X_train, y_train)
predict_mode = classifier is not None
last_pred = None
delete_pending = False

if predict_mode:
    print("Loaded existing model — starting in PREDICT mode. Press 'p' to retrain.")

cap = cv2.VideoCapture(0)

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

    if predict_mode and classifier is not None and features is not None:
        pred = int(classifier.predict([features])[0])
        if pred != last_pred:
            print(f"Prediction: {pred}")
            last_pred = pred
        cv2.putText(frame, f"Prediction: {pred}", (10, 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

    classes = sorted(set(y_train))
    counts = ", ".join(f"{c}:{y_train.count(c)}" for c in classes) or "none"
    cv2.putText(frame, f"Samples: {counts}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    if features is None:
        cv2.putText(frame, "No hand detected", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    cv2.imshow("Meow Recognition", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == 0xFF:
        continue
    
    if delete_pending:
        delete_pending = False
        if ord('0') <= key <= ord('9'):
            label = key - ord('0')
            if label in y_train:
                keep = [i for i, c in enumerate(y_train) if c != label]
                X_train = [X_train[i] for i in keep]
                y_train = [y_train[i] for i in keep]
                # Refit classifier (or disable predict mode if not enough classes left)
                new_clf = fit_classifier(X_train, y_train)
                if new_clf is None:
                    classifier = None
                    if predict_mode:
                        predict_mode = False
                        print("Predict mode OFF — fewer than 2 classes remain.")
                else:
                    classifier = new_clf
                last_pred = None
                print(f"Deleted class {label}. Remaining samples: {len(X_train)}")
            else:
                print(f"Class {label} has no samples — nothing to delete.")
        else:
            print("Delete cancelled.")
        continue
    
    if key == ord('q'):
        break
    elif key == ord('d'):
        if not y_train:
            print("No training data to delete.")
        else:
            classes = sorted(set(y_train))
            print(f"Press digit to delete its class. Existing classes: {classes}")
            delete_pending = True
    elif key == ord('c'):
        X_train, y_train = [], []
        classifier = None
        predict_mode = False
        last_pred = None
        if os.path.exists(MODEL_PATH):
            os.remove(MODEL_PATH)
            print(f"Cleared training data and deleted {MODEL_PATH}.")
        else:
            print("Cleared training data.")
    elif key == ord('s'):
        if X_train:
            save_data(X_train, y_train)
        else:
            print("Nothing to save yet.")
    elif key == ord('p'):
        new_clf = fit_classifier(X_train, y_train)
        if new_clf is None:
            print("Need samples from at least 2 different classes before predicting.")
        else:
            classifier = new_clf
            predict_mode = not predict_mode
            last_pred = None
            print(f"Predict mode: {'ON' if predict_mode else 'OFF'} "
                  f"(trained on {len(X_train)} samples)")
    elif ord('0') <= key <= ord('9'):
        if features is None:
            print("No hand detected — can't capture a sample.")
        else:
            label = key - ord('0')
            X_train.append(features)
            y_train.append(label)
            print(f"Captured sample for class {label} "
                  f"(total for class {label}: {y_train.count(label)})")

if X_train:
    save_data(X_train, y_train)

cap.release()
cv2.destroyAllWindows()
hands.close()