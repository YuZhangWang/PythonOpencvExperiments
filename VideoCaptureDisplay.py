# @author: YuZhangWang
# @date: 2022-02-13 17:33:41
# @link: https://yuzhang.wang/

import cv2

# 学习视频输出和退出

Cap = cv2.VideoCapture(0)
Cap.set(3, 640)
Cap.set(4, 480)
Cap.set(10, 100)

while True:
    Success, Image = Cap.read()
    if Success:
        NewImage = cv2.flip(Image, 180)
    cv2.imshow("Video", NewImage)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
