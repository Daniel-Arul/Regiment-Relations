import os
os.environ["OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS"] = "0"

import cv2 as cv

cap = cv.VideoCapture(0)
cap.set(cv.CAP_PROP_FPS, 6)

photo_count=1

while True:
    ret, frame = cap.read()
 
    if not ret:
        break

    cv.imshow('frame', frame)
    filename = f'collected_photos/photo_set_{photo_count:03d}.jpg'
    cv.imwrite(filename, frame)
    photo_count += 1

    if cv.waitKey(1) == ord('q'):
        break
 
cap.release()
cv.destroyAllWindows()
