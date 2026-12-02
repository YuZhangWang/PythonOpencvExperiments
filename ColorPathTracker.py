# @author: YuZhangWang
# @date: 2022-02-13 17:33:41
# @link: https://yuzhang.wang/

"""Track colored objects with a webcam and draw their movement paths."""

from __future__ import annotations

import cv2
import numpy as np

FrameWidth = 640
FrameHeight = 480
MinimumContourArea = 500
DrawRadius = 8

ColorRanges = (
    ((0, 91, 0), (9, 255, 255), (0, 0, 255)),
    ((104, 100, 33), (174, 255, 226), (255, 0, 0)),
    ((77, 150, 0), (91, 255, 255), (0, 255, 0)),
)

ColorPoint = tuple[int, int, int]


def FindContourPoint(Mask: np.ndarray) -> tuple[int, int] | None:
    """Return the top-center of the largest qualifying contour."""
    Contours, _ = cv2.findContours(
        Mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE,
    )
    BestRectangle = None
    BestArea = MinimumContourArea
    for Contour in Contours:
        Area = cv2.contourArea(Contour)
        if Area > BestArea:
            Perimeter = cv2.arcLength(Contour, True)
            ApproximateContour = cv2.approxPolyDP(Contour, 0.02 * Perimeter, True)
            BestRectangle = cv2.boundingRect(ApproximateContour)
            BestArea = Area

    if BestRectangle is None:
        return None
    XValue, YValue, WidthValue, _ = BestRectangle
    return XValue + WidthValue // 2, YValue


def FindColorPoints(
    Frame: np.ndarray,
    Canvas: np.ndarray,
    TrackedColors: tuple[tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]], ...],
) -> list[ColorPoint]:
    """Find all matched color points and draw the current marker positions."""
    HsvFrame = cv2.cvtColor(Frame, cv2.COLOR_BGR2HSV)
    NewPoints = []
    for ColorIndex, (Lower, Upper, DrawColor) in enumerate(TrackedColors):
        Mask = cv2.inRange(HsvFrame, np.array(Lower), np.array(Upper))
        ContourPoint = FindContourPoint(Mask)
        if ContourPoint is None:
            continue
        XValue, YValue = ContourPoint
        NewPoints.append((XValue, YValue, ColorIndex))
        cv2.circle(Canvas, ContourPoint, DrawRadius, DrawColor, cv2.FILLED)
    return NewPoints


def DrawPath(
    Canvas: np.ndarray,
    Points: list[ColorPoint],
    TrackedColors: tuple[tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]], ...],
) -> None:
    """Draw the accumulated path for each tracked color."""
    for XValue, YValue, ColorIndex in Points:
        cv2.circle(
            Canvas,
            (XValue, YValue),
            DrawRadius,
            TrackedColors[ColorIndex][2],
            cv2.FILLED,
        )


def Main() -> None:
    """Open the webcam until the user presses Q."""
    Capture = cv2.VideoCapture(0)
    Capture.set(cv2.CAP_PROP_FRAME_WIDTH, FrameWidth)
    Capture.set(cv2.CAP_PROP_FRAME_HEIGHT, FrameHeight)
    Capture.set(cv2.CAP_PROP_BRIGHTNESS, 150)
    PathPoints: list[ColorPoint] = []

    try:
        if not Capture.isOpened():
            raise RuntimeError("无法打开摄像头")

        while True:
            Success, Frame = Capture.read()
            if not Success:
                print("读取摄像头画面失败。")
                break

            ImageResult = Frame.copy()
            NewPoints = FindColorPoints(Frame, ImageResult, ColorRanges)
            PathPoints.extend(NewPoints)
            DrawPath(ImageResult, PathPoints, ColorRanges)

            MirrorImage = cv2.flip(ImageResult, 1)
            cv2.imshow("Color Path Tracker", MirrorImage)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        Capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    Main()
