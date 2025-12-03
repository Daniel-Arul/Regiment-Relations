import pandas as pd
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
import cv2
import mediapipe as mp
import os
from exercise_labels import num_to_label, sequences

class LiveClassifier:
    def __init__(self, csv_path, k=5):
        self.prev_states = [0]
        self.csv_path = csv_path
        self.k = k
        self.exercises = num_to_label
        self.reps = {"Pull-ups": 0, "Push-ups": 0, "Squats": 0}

        self.load_data()
        self.train_model()

        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        self.pose = self.mp_pose.Pose()

        self.start()

    def load_data(self):
        df = pd.read_csv(self.csv_path)
        self.X = df.loc[:, "NOSE_X":"RIGHT_FOOT_INDEX_Z"].to_numpy()
        self.y = df["EXERCISE"].to_numpy()

    def train_model(self):
        self.model = KNeighborsClassifier(n_neighbors=self.k)
        self.model.fit(self.X, self.y)

    def extract_pose_data(self, results):
        if not results.pose_landmarks:
            return None

        landmarks = []
        for landmark in results.pose_landmarks.landmark:
            landmarks.extend([landmark.x, landmark.y, landmark.z])

        return np.array(landmarks)

    def get_rep_str(self):
        rep_str = ""
        for key, value in self.reps.items():
            rep_str += key + ": " + str(value) + "\n"
        return rep_str
    
    def predict(self, landmarks):
        probs = self.model.predict_proba([landmarks])[0]
        pred = self.model.predict([landmarks])[0]
        return pred, probs

    def start(self):
        os.environ["OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS"] = "0"

        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_EXPOSURE, 0.5)
        cap.set(cv2.CAP_PROP_GAIN, 1)

        while True:
            
            ret, frame = cap.read()
            
            if not ret:
                break

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.pose.process(frame_rgb)

            if results.pose_landmarks:
                self.mp_drawing.draw_landmarks(
                    frame, results.pose_landmarks, self.mp_pose.POSE_CONNECTIONS
                )

                landmarks = self.extract_pose_data(results)

                if landmarks is not None:
                    pred, probs = self.predict(landmarks)
                    threshold = 0.6 if pred == 0 else 1
                    if pred != self.prev_states[-1] and max(probs) >= threshold:
                        if len(self.prev_states) == 3:
                            self.prev_states.pop(0)
                        self.prev_states.append(pred)
                        for key, value in sequences.items():
                            if value == self.prev_states:
                                self.reps[key] = self.reps.get(key, 0) + 1
                                break
                    
                    rep_str = self.get_rep_str().split("\n")
                    cv2.putText(
                        frame,
                        f"Prediction: {self.exercises[pred]}",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        2
                    )

                    for idx, value in enumerate(rep_str):
                        cv2.putText(
                        frame,
                        f"{value}",
                        (20 , 100 + idx * 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 0),
                        2
                    )

                    

            cv2.imshow("frame", frame)

            if cv2.waitKey(1) == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()


if __name__=="__main__":
    live_classifier = LiveClassifier("pose_analysis.csv")