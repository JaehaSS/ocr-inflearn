import cv2
import numpy as np

def find_all_longest_horizontal_lines_cv2(image: np.ndarray,
                                          tolerance: float = 0.95,
                                          canny_thresh1: int = 50,
                                          canny_thresh2: int = 150,
                                          hough_thresh: int = 100,
                                          max_gap: int = 5) -> list[int]:
    """
    Detect long horizontal lines using Canny + HoughLinesP.
    Returns:
        Sorted list of unique row (y) indices where long horizontal lines appear.
    """
    h, w = image.shape[:2]
    # 1) Edge detection
    gray  = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur  = cv2.GaussianBlur(gray, (5,5), 0)
    edges = cv2.Canny(blur, canny_thresh1, canny_thresh2)

    # 2) HoughLine detection
    min_len = int(w * tolerance)
    lines = cv2.HoughLinesP(edges,
                             rho=1,
                             theta=np.pi/180,
                             threshold=hough_thresh,
                             minLineLength=min_len,
                             maxLineGap=max_gap)
    # 3) Filter horizontal lines and collect their y‑positions
    rows = set()
    if lines is not None:
        for x1, y1, x2, y2 in lines[:,0]:
            if abs(y1 - y2) <= 2:              # nearly horizontal
                rows.add(int(round((y1 + y2) / 2)))

    return sorted(rows)

if __name__=='__main__':

    from pathlib import Path

    img_file = Path("output_vertical_half/segment_1/segment_2/left_half.jpg")
    image = cv2.imread(img_file)
    find_all_longest_horizontal_lines_cv2(
        image=image,
        tolerance=0.8
    )