# @author: YuZhangWang
# @date: 2022-02-13 17:33:41
# @link: https://yuzhang.wang/

import cv2
import numpy as np
# 学习将图片灰度、模糊、边缘检测、扩张、侵蚀处理

Image = cv2.imread("picture/lena.png")
Kernel = np.ones((5, 5), np.uint8)

ImageGray = cv2.cvtColor(Image, cv2.COLOR_BGR2GRAY)
ImageBlur = cv2.GaussianBlur(ImageGray, (7, 7), 0)
ImageCanny = cv2.Canny(Image, 150, 200)
ImageDialation = cv2.dilate(ImageCanny, Kernel, iterations=2)
ImageEroded = cv2.erode(ImageDialation, Kernel, iterations=1)

cv2.imshow("Gray Image", ImageGray)
cv2.imshow("Blur Image", ImageBlur)
cv2.imshow("Caanny Image", ImageCanny)
cv2.imshow("Dialation Image", ImageDialation)
cv2.imshow("Eroded Image", ImageEroded)
cv2.waitKey(0)
