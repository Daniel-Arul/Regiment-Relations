import os
os.environ["OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS"] = "0"

import cv2 as cv
import mediapipe as mp
import cv2

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
pose = mp_pose.Pose()


cap = cv.VideoCapture(0)
cap.set(cv.CAP_PROP_FPS, 30)
cap.set(cv.CAP_PROP_EXPOSURE, 0.5)
cap.set(cv.CAP_PROP_GAIN, 1)

photo_count=1

while True:
    ret, frame = cap.read()
 
    if not ret:
        break

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = pose.process(frame_rgb)

    # if result.pose_landmarks:
    #     mp_drawing.draw_landmarks(frame, result.pose_landmarks, mp_pose.POSE_CONNECTIONS)

    cv.imshow('frame', frame)
    # filename = f'collected_photos/photo_set_{photo_count:03d}.jpg'
    # cv.imwrite(filename, frame)
    photo_count += 1

    if cv.waitKey(1) == ord('q'):
        break
    if cv.waitKey(1) == ord('t'):
        filename = f'collected_photos/pullups/down/photo_set_2{photo_count:03d}.jpg'
        cv.imwrite(filename, frame)

cap.release()
cv.destroyAllWindows()
