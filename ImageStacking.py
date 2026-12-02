# @author: YuZhangWang
# @date: 2022-02-13 17:33:41
# @link: https://yuzhang.wang/

import cv2
import numpy as np

# 将图像结合在一起
Kernel = np.ones((5, 5), np.uint8)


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


Image = cv2.imread("picture/lena.png")
ImageGray = cv2.cvtColor(Image, cv2.COLOR_BGR2GRAY)
ImageBlur = cv2.GaussianBlur(ImageGray, (7, 7), 0)
ImageCanny = cv2.Canny(Image, 150, 200)
ImageDialation = cv2.dilate(ImageCanny, Kernel, iterations=1)
ImageEroded = cv2.erode(ImageDialation, Kernel, iterations=1)

ImageStack = StackImages(0.5, ([Image, ImageGray, ImageBlur], [ImageCanny, ImageDialation, ImageEroded]))

# imgHor = np.hstack((img,img))
# imgVer = np.vstack((img,img))
#
# cv2.imshow("Horizontal",imgHor)
# cv2.imshow("Vertical",imgVer)
cv2.imshow("ImageStack", ImageStack)

cv2.waitKey(0)
