import cv2

cam = cv2.VideoCapture(0)
ret, frame = cam.read()
if ret:
    cv2.imshow("Test Frame", frame)
    cv2.waitKey(2000)
cam.release()
cv2.destroyAllWindows()
