# @author: YuZhangWang
# @date: 2022-02-13 17:33:41
# @link: https://yuzhang.wang/

import cv2
import numpy as np
# 弯曲视角，使其正常显示(变成鸟瞰图)

Image = cv2.imread("picture/cards.jpg")

Width, Height = 250, 350
Pts1 = np.float32([[111, 219], [287, 188], [154, 482], [352, 440]])
Pts2 = np.float32([[0, 0], [Width, 0], [0, Height], [Width, Height]])
Matrix = cv2.getPerspectiveTransform(Pts1, Pts2)
ImageOutput = cv2.warpPerspective(Image, Matrix, (Width, Height))

cv2.imshow("Image", Image)
cv2.imshow("Output", ImageOutput)

cv2.waitKey(0)
