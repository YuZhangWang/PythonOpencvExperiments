# @author: YuZhangWang
# @date: 2022-02-13 17:33:41
# @link: https://yuzhang.wang/

import cv2
import numpy as np
# 添加按钮，调节参数显示物体本身的白色轮廓，然后再添加上本身的颜色


def Empty(FirstValue):
    pass


def StackImages(Scale, ImageArray):
    Rows = len(ImageArray)
    Cols = len(ImageArray[0])
    RowsAvailable = isinstance(ImageArray[0], list)
    Width = ImageArray[0][0].shape[1]
    Height = ImageArray[0][0].shape[0]
    if RowsAvailable:
        for XValue in range(0, Rows):
            for YValue in range(0, Cols):
                if ImageArray[XValue][YValue].shape[:2] == ImageArray[0][0].shape[:2]:
                    ImageArray[XValue][YValue] = cv2.resize(ImageArray[XValue][YValue], (0, 0), None, Scale, Scale)
                else:
                    ImageArray[XValue][YValue] = cv2.resize(
                        ImageArray[XValue][YValue],
                        (ImageArray[0][0].shape[1], ImageArray[0][0].shape[0]),
                        None,
                        Scale,
                        Scale,
                    )
                if len(ImageArray[XValue][YValue].shape) == 2:
                    ImageArray[XValue][YValue] = cv2.cvtColor(ImageArray[XValue][YValue], cv2.COLOR_GRAY2BGR)
        ImageBlank = np.zeros((Height, Width, 3), np.uint8)
        Hor = [ImageBlank] * Rows
        [ImageBlank] * Rows
        for XValue in range(0, Rows):
            Hor[XValue] = np.hstack(ImageArray[XValue])
        Ver = np.vstack(Hor)
    else:
        for XValue in range(0, Rows):
            if ImageArray[XValue].shape[:2] == ImageArray[0].shape[:2]:
                ImageArray[XValue] = cv2.resize(ImageArray[XValue], (0, 0), None, Scale, Scale)
            else:
                ImageArray[XValue] = cv2.resize(
                    ImageArray[XValue], (ImageArray[0].shape[1], ImageArray[0].shape[0]), None, Scale, Scale
                )
            if len(ImageArray[XValue].shape) == 2:
                ImageArray[XValue] = cv2.cvtColor(ImageArray[XValue], cv2.COLOR_GRAY2BGR)
        Hor = np.hstack(ImageArray)
        Ver = Hor
    return Ver


Path = "picture/lambo.png"
cv2.namedWindow("TrackBars")
cv2.resizeWindow("TrackBars", 640, 240)
cv2.createTrackbar("Hue Min", "TrackBars", 0, 179, Empty)
cv2.createTrackbar("Hue Max", "TrackBars", 19, 179, Empty)
cv2.createTrackbar("Sat Min", "TrackBars", 110, 255, Empty)
cv2.createTrackbar("Sat Max", "TrackBars", 240, 255, Empty)
cv2.createTrackbar("Val Min", "TrackBars", 153, 255, Empty)
cv2.createTrackbar("Val Max", "TrackBars", 255, 255, Empty)

while True:
    Image = cv2.imread(Path)
    ImageHsv = cv2.cvtColor(Image, cv2.COLOR_BGR2HSV)
    HMin = cv2.getTrackbarPos("Hue Min", "TrackBars")
    HMax = cv2.getTrackbarPos("Hue Max", "TrackBars")
    SMin = cv2.getTrackbarPos("Sat Min", "TrackBars")
    SMax = cv2.getTrackbarPos("Sat Max", "TrackBars")
    VMin = cv2.getTrackbarPos("Val Min", "TrackBars")
    VMax = cv2.getTrackbarPos("Val Max", "TrackBars")
    print(HMin, HMax, SMin, SMax, VMin, VMax)
    Lower = np.array([HMin, SMin, VMin])
    Upper = np.array([HMax, SMax, VMax])
    Mask = cv2.inRange(ImageHsv, Lower, Upper)
    ImageResult = cv2.bitwise_and(Image, Image, mask=Mask)

    # cv2.imshow("Original", img)
    # cv2.imshow("HSV", imgHSV)
    # cv2.imshow("Mask", mask)
    # cv2.imshow("Result", imgResult)

    ImageStack = StackImages(0.6, ([Image, ImageHsv], [Mask, ImageResult]))
    cv2.imshow("Stack Images", ImageStack)

    cv2.waitKey(1)
