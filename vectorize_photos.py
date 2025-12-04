import cv2
import mediapipe as mp
import csv
import os
import numpy as np
from exercise_labels import label_to_num



def calculate_angle(point1, point2, point3):
    a = np.array([point1.x, point1.y])
    b = np.array([point2.x, point2.y])
    c = np.array([point3.x, point3.y])
    
    ba = a - b
    bc = c - b
    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    angle = np.arccos(np.clip(cosine_angle, -1.0, 1.0))

    return np.degrees(angle)/360

def extract_pose_data(landmarks, frame_number, csv_data, exercise_no, path):
    row = [frame_number]
    
    normalized = os.path.normpath(path)
    path_elements = normalized.split(os.sep)

    ex_0 = label_to_num[path_elements[-2]]
    ex_1 = 1 if path_elements[-1] == "up" else 0

    ex_str = str(ex_0) + str(ex_1)
    

    for landmark in landmarks:
        row.extend([landmark.x, landmark.y, landmark.z])
    
    row.extend([ex_str])
    print(ex_str)
    csv_data.append(row)

def vectorize_photos():
    exercise_no = 0

    mp_pose = mp.solutions.pose
    mp_drawing = mp.solutions.drawing_utils
    pose = mp_pose.Pose()

    frame_number = 0
    csv_data = []

    header = ['Frame']
    landmark_names = [landmark.name for landmark in mp_pose.PoseLandmark]
    for name in landmark_names:
        header.extend([f'{name}_X', f'{name}_Y', f'{name}_Z'])
    header.extend(["EXERCISE"])

    for path, _, files in os.walk("collected_photos"):
        if files:
            for img in files:
                cap = cv2.VideoCapture(os.path.join(path, img))
                ret, frame = cap.read()
                if not ret:
                    break

                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = pose.process(frame_rgb)

                if result.pose_landmarks:
                    mp_drawing.draw_landmarks(frame, result.pose_landmarks, mp_pose.POSE_CONNECTIONS)
                    extract_pose_data(result.pose_landmarks.landmark, frame_number, csv_data, exercise_no, path)

                cv2.imshow('MediaPipe Pose', frame)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                
                frame_number += 1
            exercise_no += 1

    cap.release()
    cv2.destroyAllWindows()
    return header, csv_data

if __name__=="__main__":
    output_csv = "pose_analysis.csv"
    header, csv_data = vectorize_photos()
    with open(output_csv, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(header)
        writer.writerows(csv_data)

    print(f"Pose analysis data saved to {output_csv}")