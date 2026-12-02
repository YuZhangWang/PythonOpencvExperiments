# @author: YuZhangWang
# @date: 2024-12-03 13:55:54
# @link: https://yuzhang.wang/

import cv2
import mediapipe as mp
import numpy as np

# 设置摄像头参数
FrameWidth = 640
FrameHeight = 480
Cap = cv2.VideoCapture(0)
Cap.set(3, FrameWidth)
Cap.set(4, FrameHeight)
Cap.set(10, 80)

# MediaPipe Tasks API 初始化
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

Options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=2,
    min_hand_detection_confidence=0.4,
    min_hand_presence_confidence=0.4,
    min_tracking_confidence=0.4,
)
Landmarker = HandLandmarker.create_from_options(Options)

PAD = 40  # 边缘镜像扩展宽度

# 轨迹存储
CurrentPointsValue = []
HandDetected = False
LostFrames = 0
LostTolerance = 8
PrevPos = None
SmoothAlpha = 0.75

DisplayNumber = -1  # 识别到的数字，-1表示未识别
StableNumberValue = -1  # 帧稳定确认用的缓存数字
StableCount = 0  # 相同数字连续帧数
StableFrames = 5  # 连续5帧相同才显示


# 高光压缩（轻量版）
def CompressHighlights(ImageBgr):
    HsvValue = cv2.cvtColor(ImageBgr, cv2.COLOR_BGR2HSV)
    HeightValue, Text, Value = cv2.split(HsvValue)
    Mask = Value > 200
    Value[Mask] = 200 + ((Value[Mask].astype(np.float32) - 200) * 0.3).astype(np.uint8)
    HsvValue = cv2.merge((HeightValue, Text, Value))
    return cv2.cvtColor(HsvValue, cv2.COLOR_HSV2BGR)


# 手部几何校验：宽松过滤人脸误检（只保留中指明显长于掌宽的特征）
def IsRealHand(Lms):
    def FourthValue(AData, BData):
        return np.linalg.norm([Lms[AData].x - Lms[BData].x, Lms[AData].y - Lms[BData].y])

    PalmW = max(FourthValue(5, 17), 1e-6)
    FingerLens = [FourthValue(8, 5), FourthValue(12, 9), FourthValue(16, 13), FourthValue(20, 17)]
    MidRatio = FourthValue(9, 12) / PalmW
    # 拳头/全弯形态也放行，其余要求中指显著长于掌宽
    return not (MidRatio < 0.7 and max(FingerLens) > PalmW * 1.0)


# 手势识别：根据手指伸展状态判断数字 1-10
def RecognizeNumber(HandLandmarksList):
    def Dist(AData, BData, Lms):
        return np.linalg.norm([Lms[AData].x - Lms[BData].x, Lms[AData].y - Lms[BData].y])

    # 夹角法判断手指伸直：mcp->pip 与 pip->tip 两个向量方向一致为直，与手姿态无关
    def IsStraight(Lms, Tip, Pip, Mcp):
        V1 = (Lms[Pip].x - Lms[Mcp].x, Lms[Pip].y - Lms[Mcp].y)
        V2 = (Lms[Tip].x - Lms[Pip].x, Lms[Tip].y - Lms[Pip].y)
        Len1 = np.hypot(*V1)
        Len2 = np.hypot(*V2)
        if Len1 == 0 or Len2 == 0:
            return False
        CosAng = (V1[0] * V2[0] + V1[1] * V2[1]) / (Len1 * Len2)
        return CosAng > 0.7

    Hands = []
    for Lms in HandLandmarksList:
        ThumbValue = Dist(4, 17, Lms) > Dist(3, 17, Lms)
        FingersValue = [
            IsStraight(Lms, 8, 6, 5),  # 食指
            IsStraight(Lms, 12, 10, 9),  # 中指
            IsStraight(Lms, 16, 14, 13),  # 无名指
            IsStraight(Lms, 20, 18, 17),  # 小指
        ]
        Hands.append((ThumbValue, FingersValue, Lms))

    # 10 = 拳头（四指全弯）
    if not FingersValue[0] and not FingersValue[1] and not FingersValue[2] and not FingersValue[3]:
        return 10

    ThumbValue, FingersValue, Lms = Hands[0]
    Index, Mid, Ring, Pinky = FingersValue
    TipDist = Dist(8, 4, Lms)  # 食指指尖到拇指尖距离
    IndexLen = Dist(8, 6, Lms)  # 食指指尖到中间关节（判定9用相对参照）

    if ThumbValue and Index and Mid and Ring and Pinky:
        return 5
    if not ThumbValue and Index and Mid and Ring and Pinky:
        return 4
    if not ThumbValue and not Index and Mid and Ring and Pinky:
        return 3
    if not ThumbValue and Index and Mid and not Ring and not Pinky:
        return 2
    if not ThumbValue and Index and not Mid and not Ring and not Pinky:
        return 1
    # 9 = OK状：指尖相触（比食指半长还近），中指弯
    if ThumbValue and not Mid and IndexLen > 0 and TipDist < IndexLen * 0.8:
        return 9
    # 6 = 拇指+小指
    if ThumbValue and not Index and not Mid and not Ring and Pinky:
        return 6
    # 7 = 拇指+食指+中指伸直，指尖明显张开
    if ThumbValue and Index and Mid and not Ring and not Pinky and TipDist >= IndexLen * 0.8:
        return 7
    # 8 = 拇指+食指伸直（枪形），指尖分开
    if ThumbValue and Index and not Mid and not Ring and not Pinky and TipDist >= IndexLen * 0.8:
        return 8
    return -1


# 轨迹平滑（窗口更小）
def SmoothPoints(Points, WindowSize=3):
    if len(Points) < WindowSize:
        return Points
    Smoothed = []
    for Index in range(len(Points)):
        Start = max(0, Index - 1)
        End = min(len(Points), Index + 2)
        AvgX = np.mean([PointerValue[0] for PointerValue in Points[Start:End]])
        AvgY = np.mean([PointerValue[1] for PointerValue in Points[Start:End]])
        Smoothed.append([int(AvgX), int(AvgY)])
    return Smoothed


while True:
    Success, ImageValue = Cap.read()
    if not Success:
        break

    # 轻量预处理 + 边缘镜像扩展
    Processed = CompressHighlights(ImageValue)
    Padded = cv2.copyMakeBorder(Processed, PAD, PAD, PAD, PAD, cv2.BORDER_REFLECT_101)
    ImageRgb = cv2.cvtColor(Padded, cv2.COLOR_BGR2RGB)
    MpImage = mp.Image(image_format=mp.ImageFormat.SRGB, data=ImageRgb)
    Results = Landmarker.detect(MpImage)

    if Results.hand_landmarks:
        # 过滤人脸误检，只保留真正的手
        HandsReal = [Lm for Lm in Results.hand_landmarks if IsRealHand(Lm)]
        if HandsReal:
            LostFrames = 0
            HandDetected = True
            Number = RecognizeNumber(HandsReal)
            # 帧稳定：连续STABLE_FRAMES帧相同才更新显示，防抖动误判
            if Number == StableNumberValue and Number > 0:
                StableCount += 1
            else:
                StableNumberValue = Number
                StableCount = 0
            DisplayNumber = DisplayNumber if StableCount < StableFrames else StableNumberValue
            HandLandmarks = HandsReal[0]
            FingerTip = HandLandmarks[8]
            HeightValue, Width, _ = ImageValue.shape
            XValue = int(FingerTip.x * (Width + 2 * PAD)) - PAD
            YValue = int(FingerTip.y * (HeightValue + 2 * PAD)) - PAD
            XValue = max(0, min(Width - 1, XValue))
            YValue = max(0, min(HeightValue - 1, YValue))

            if PrevPos is not None:
                XValue = int(SmoothAlpha * XValue + (1 - SmoothAlpha) * PrevPos[0])
                YValue = int(SmoothAlpha * YValue + (1 - SmoothAlpha) * PrevPos[1])
            PrevPos = (XValue, YValue)

            CurrentPointsValue.append([XValue, YValue])
            cv2.circle(ImageValue, (XValue, YValue), 6, (255, 179, 142), cv2.FILLED)
    else:
        LostFrames += 1
        if LostFrames > LostTolerance:
            CurrentPointsValue = []
            HandDetected = False
            PrevPos = None
            DisplayNumber = -1

    # 绘制轨迹
    if CurrentPointsValue:
        for Index in range(1, len(CurrentPointsValue)):
            cv2.line(
                ImageValue,
                (CurrentPointsValue[Index - 1][0], CurrentPointsValue[Index - 1][1]),
                (CurrentPointsValue[Index][0], CurrentPointsValue[Index][1]),
                (255, 179, 142),
                3,
            )

    # 镜像显示
    ImageValue = cv2.flip(ImageValue, 1)
    ResizedImage = cv2.resize(ImageValue, (960, 720))

    # 状态文字
    Status = "Tracking" if HandDetected else "No Hand"
    Color = (0, 255, 0) if HandDetected else (0, 0, 255)
    cv2.putText(ResizedImage, Status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, Color, 2)

    # 右上角显示识别到的数字（按文本宽度动态定位，不超窗口）
    if DisplayNumber > 0:
        TextValue = str(DisplayNumber)
        Scale = 4.0 if len(TextValue) == 1 else 3.2
        (Tw, Th), _ = cv2.getTextSize(TextValue, cv2.FONT_HERSHEY_SIMPLEX, Scale, 8)
        PosX = 960 - Tw - 40
        PosY = Th + 40
        cv2.putText(ResizedImage, TextValue, (PosX, PosY), cv2.FONT_HERSHEY_SIMPLEX, Scale, (255, 255, 0), 8)

    cv2.namedWindow("Hand Tracking", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Hand Tracking", 960, 720)
    cv2.imshow("Hand Tracking", ResizedImage)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

Cap.release()
cv2.destroyAllWindows()
