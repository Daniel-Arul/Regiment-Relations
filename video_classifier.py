import numpy as np
import sys

import cv2
import joblib
import mediapipe as mp
import os

import tkinter as tk
from tkinter import filedialog

from exercise_labels import num_to_label, sequences, state_thresholds


class VideoClassifier:
    def __init__(self, model_path):
        self.prev_states = [0]
        self.reps = {name: 0 for name in sequences.keys()}
        self.model_path = model_path
        self.model = joblib.load(self.model_path)
        self.exercises = num_to_label
        self.video_path = self.select_video()
        self.max_seq_len = max(len(seq) for seq in sequences.values())

        if not self.video_path:
            raise ValueError("No video selected for classification.")

        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        self.pose = self.mp_pose.Pose()

        self.start()

    def select_video(self):
        root = tk.Tk()
        root.withdraw()
        root.update()
        file_path = filedialog.askopenfilename(
            title="Select video file",
            filetypes=[
                ("Video files", "*.mp4;*.mov;*.avi;*.mkv;*.wmv"),
                ("All files", "*.*"),
            ],
        )
        root.destroy()
        return file_path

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

        cap = cv2.VideoCapture(self.video_path)

        frame_count = 0

        while True:
            
            ret, frame = cap.read()
            
            if not ret:
                break

            if frame_count % 4 != 0:
                frame_count += 1
                continue

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.pose.process(frame_rgb)
            frame_count += 1

            if results.pose_landmarks:
                self.mp_drawing.draw_landmarks(
                    frame, results.pose_landmarks, self.mp_pose.POSE_CONNECTIONS
                )

                landmarks = self.extract_pose_data(results)

                if landmarks is not None:
                    pred, probs = self.predict(landmarks)
                    threshold = state_thresholds.get(pred, 0.6)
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

            cv2.imshow("Video Classification", frame)

            if cv2.waitKey(1) == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    VideoClassifier(model_path=sys.argv[1])
