import cv2
import mediapipe as mp
import csv
import os
import numpy as np


def calculate_angle(point1, point2, point3):
    a = np.array([point1.x, point1.y])
    b = np.array([point2.x, point2.y])
    c = np.array([point3.x, point3.y])
    
    ba = a - b
    bc = c - b
    cosine_angle = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc))
    angle = np.arccos(np.clip(cosine_angle, -1.0, 1.0))

    return np.degrees(angle)/360

def extract_pose_data(landmarks, frame_number, csv_data):
    right_wrist = landmarks[mp_pose.PoseLandmark.RIGHT_WRIST.value]
    right_elbow = landmarks[mp_pose.PoseLandmark.RIGHT_ELBOW.value]
    right_shoulder = landmarks[mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
    left_hip = landmarks[mp_pose.PoseLandmark.LEFT_HIP.value]
    right_hip = landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value]
    right_arm_angle = calculate_angle(right_wrist, right_elbow, right_shoulder)
    
    # print(f"Right arm angle: {right_arm_angle:.2f} degrees")
    # print(f"Left hip: (x: {left_hip.x:.3f}, y: {left_hip.y:.3f}, z: {left_hip.z:.3f})")
    # print(f"Right hip: (x: {right_hip.x:.3f}, y: {right_hip.y:.3f}, z: {right_hip.z:.3f})")
    # print()
    
    csv_data.append([
        frame_number,
        right_arm_angle,
        left_hip.x, left_hip.y, left_hip.z,
        right_hip.x, right_hip.y, right_hip.z
    ])


video_path = 'training_data/'
output_csv = 'pose_analysis.csv'

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose = mp_pose.Pose()

frame_number = 0
csv_data = []

for img in os.listdir("training_data/"):
    cap = cv2.VideoCapture(os.path.join(video_path, img))
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = pose.process(frame_rgb)

        if result.pose_landmarks:
            mp_drawing.draw_landmarks(frame, result.pose_landmarks, mp_pose.POSE_CONNECTIONS)
            extract_pose_data(result.pose_landmarks.landmark, frame_number, csv_data)


        cv2.imshow('MediaPipe Pose', frame)
        
        key = cv2.waitKey(0) & 0xFF
        if key == ord('q'):
            break
        
        frame_number += 1

cap.release()
cv2.destroyAllWindows()

with open(output_csv, 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(['Frame', 'Right_Arm_Angle', 'Left_Hip_X', 'Left_Hip_Y', 'Left_Hip_Z', 'Right_Hip_X', 'Right_Hip_Y', 'Right_Hip_Z'])
    writer.writerows(csv_data)

print(f"Pose analysis data saved to {output_csv}")