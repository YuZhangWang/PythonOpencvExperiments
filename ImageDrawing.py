# @author: YuZhangWang
# @date: 2022-02-13 17:33:41
# @link: https://yuzhang.wang/

import cv2
import numpy as np
# 学习设置图片大小颜色、在图片上画线、画矩形、画圆、显示文字

Image = np.zeros((512, 512, 3), np.uint8)
# print(img)
# img[:] = 255,0,0

cv2.line(Image, (0, 0), (Image.shape[1], Image.shape[0]), (0, 255, 0), 3)
cv2.rectangle(Image, (0, 0), (250, 350), (0, 0, 255), 2)
cv2.circle(Image, (400, 50), 30, (255, 255, 0), 5)
cv2.putText(Image, "OPENCV   ", (300, 100), cv2.FONT_HERSHEY_COMPLEX, 1, (0, 150, 0), 3)

cv2.imshow("Image", Image)

cv2.waitKey(0)
