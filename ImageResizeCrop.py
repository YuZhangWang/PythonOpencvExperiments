# @author: YuZhangWang
# @date: 2022-02-13 17:33:41
# @link: https://yuzhang.wang/

import cv2
# 学习重新设置图片大小、裁剪图片

Image = cv2.imread("picture/test.jpg")
print(Image.shape)

ImageResize = cv2.resize(Image, (300, 300))
print(ImageResize.shape)

ImageCropped = Image[0:200, 200:500]

cv2.imshow("Image", Image)
cv2.imshow("Image Resize", ImageResize)
cv2.imshow("Image Cropped", ImageCropped)

cv2.waitKey(0)
