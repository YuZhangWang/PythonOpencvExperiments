# @author: YuZhangWang
# @date: 2022-02-13 17:33:40
# @link: https://yuzhang.wang/

import cv2
import numpy as np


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


def GetContours(Image):
    Contours, Hierarchy = cv2.findContours(Image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for Count in Contours:
        Area = cv2.contourArea(Count)
        print(Area)
        if Area > 500:
            cv2.drawContours(ImageContour, Count, -1, (255, 0, 0), 3)
            Peri = cv2.arcLength(Count, True)
            # print(peri)
            Approx = cv2.approxPolyDP(Count, 0.02 * Peri, True)
            # print(approx)
            print(len(Approx))
            ObjectCor = len(Approx)
            XValue, YValue, Width, Height = cv2.boundingRect(Approx)

            if ObjectCor == 3:
                ObjectType = "Tri"
            elif ObjectCor == 4:
                AspRatio = Width / float(Height)
                ObjectType = "Square" if AspRatio > 0.95 and AspRatio < 1.05 else "Rectangle"
            elif ObjectCor > 4:
                ObjectType = "Circles"
            else:
                ObjectType = "None"

            cv2.rectangle(ImageContour, (XValue, YValue), (XValue + Width, YValue + Height), (0, 255, 0), 2)
            cv2.putText(
                ImageContour,
                ObjectType,
                (XValue + (Width // 2) - 10, YValue + (Height // 2) - 10),
                cv2.FONT_HERSHEY_COMPLEX,
                0.7,
                (0, 0, 0),
                2,
            )


Path = "picture/shapes.png"
Image = cv2.imread(Path)
ImageContour = Image.copy()

ImageGray = cv2.cvtColor(Image, cv2.COLOR_BGR2GRAY)
ImageBlur = cv2.GaussianBlur(ImageGray, (7, 7), 1)
ImageCanny = cv2.Canny(ImageBlur, 50, 50)
ImageBlank = np.zeros_like(Image)
GetContours(ImageCanny)

ImageStack = StackImages(0.6, ([Image, ImageGray, ImageBlur], [ImageCanny, ImageContour, ImageBlank]))

# cv2.imshow("Original",img)
# cv2.imshow("Gray",imgGray)
# cv2.imshow("Blur",imgBlur)
cv2.imshow("Stack", ImageStack)
cv2.waitKey(0)
