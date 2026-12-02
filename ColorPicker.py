# @author: YuZhangWang
# @date: 2022-02-13 17:33:41
# @link: https://yuzhang.wang/

import cv2
import numpy as np

FrameWidth = 640
FrameHeight = 480
Cap = cv2.VideoCapture(0)
Cap.set(3, FrameWidth)
Cap.set(4, FrameHeight)
Cap.set(10, 150)


def Empty(FirstValue):
    pass


cv2.namedWindow("HSV")
cv2.resizeWindow("HSV", 640, 240)
cv2.createTrackbar("HUE Min", "HSV", 0, 179, Empty)
cv2.createTrackbar("SAT Min", "HSV", 0, 255, Empty)
cv2.createTrackbar("VALUE Min", "HSV", 0, 255, Empty)
cv2.createTrackbar("HUE Max", "HSV", 179, 179, Empty)
cv2.createTrackbar("SAT Max", "HSV", 255, 255, Empty)
cv2.createTrackbar("VALUE Max", "HSV", 255, 255, Empty)

while True:
    _, Image = Cap.read()
    ImageHsv = cv2.cvtColor(Image, cv2.COLOR_BGR2HSV)

    HMin = cv2.getTrackbarPos("HUE Min", "HSV")
    HMax = cv2.getTrackbarPos("HUE Max", "HSV")
    SMin = cv2.getTrackbarPos("SAT Min", "HSV")
    SMax = cv2.getTrackbarPos("SAT Max", "HSV")
    VMin = cv2.getTrackbarPos("VALUE Min", "HSV")
    VMax = cv2.getTrackbarPos("VALUE Max", "HSV")
    print(HMin)

    Lower = np.array([HMin, SMin, VMin])
    Upper = np.array([HMax, SMax, VMax])
    MaskValue = cv2.inRange(ImageHsv, Lower, Upper)
    Result = cv2.bitwise_and(Image, Image, mask=MaskValue)

    MaskValue = cv2.cvtColor(MaskValue, cv2.COLOR_GRAY2BGR)
    HStack = np.hstack([Image, MaskValue, Result])
    # cv2.imshow('Original', img)
    # cv2.imshow('HSV Color Space', imgHsv)
    # cv2.imshow('Mask', mask)
    # cv2.imshow('Result', result)
    cv2.imshow("Horizontal Stacking", HStack)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

Cap.release()
cv2.destroyAllWindows()
