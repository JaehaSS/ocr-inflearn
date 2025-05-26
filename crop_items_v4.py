import cv2
import numpy as np

def find_all_longest_horizontal_lines_cv2(image: np.ndarray,
                                          tolerance: float = 0.95,
                                          canny_thresh1: int = 50,
                                          canny_thresh2: int = 150,
                                          hough_thresh: int = 100,
                                          max_gap: int = 5) -> list[int]:
    """
    1. Estimate dominant angle vis HoughLinesP
    2. Rotate image to deskew
    3. Detect long horizontal lines using Canny + HoughLinesP.
    Returns:
        Sorted list of unique row (y) indices where long horizontal lines appear.
    """
    h, w = image.shape[:2]
    # 1) Edge detection
    gray  = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur  = cv2.GaussianBlur(gray, (5,5), 0)
    edges = cv2.Canny(blur, canny_thresh1, canny_thresh2)

    # Step 1: Estimate dominant angles
    orient_min_length = int(w * 0.6)

    ori_lines = cv2.HoughLinesP(edges,
                             rho=1,
                             theta=np.pi/180,
                             threshold=hough_thresh,
                             minLineLength=orient_min_length,
                             maxLineGap=max_gap)
    
    if ori_lines is None:
        angle_deg = 0.0
    else:
        angles = []
        for x1, y1, x2, y2 in ori_lines[:,0]:
            dy = y2 - y1
            dx = x2 - x1
            rad_angle = np.arctan2(dy, dx)
            angle_deg = np.degrees(rad_angle)
            if abs(angle_deg) < 45: 
                angles.append(rad_angle)

        median_angle = np.median(angles)
        dominant_angle_deg = np.degrees(median_angle)

    print('Found dominant skewed angle:', dominant_angle_deg)

    # Step 2: Deskew ( rotate by - angle_deg)
    center = (w / 2, h / 2)
    matrix = cv2.getRotationMatrix2D(center, dominant_angle_deg, 1.0)
    rotated = cv2.warpAffine(
        image, matrix, (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE
    )

    # Step 3: Detect horizontal lines on the rotated image
    gray_r = cv2.cvtColor(rotated, cv2.COLOR_BGR2GRAY)
    blur_r = cv2.GaussianBlur(gray_r, (5,5), 0)
    edges_r = cv2.Canny(blur_r, canny_thresh1, canny_thresh2)

    # 2) HoughLine detection
    min_len = int(w * tolerance)
    lines_r = cv2.HoughLinesP(edges_r,
                             rho=1,
                             theta=np.pi/180,
                             threshold=hough_thresh,
                             minLineLength=min_len,
                             maxLineGap=max_gap)
    # 3) Filter horizontal lines and collect their y‑positions
    segments = [] # (row_mid, length)
    if lines_r is not None:
        print(lines_r)
        for x1, y1, x2, y2 in lines_r[:,0]:
            if abs(y1 - y2) <= 2:              # nearly horizontal
                length = abs(x2-x1)
                row_mid = int(round((y1 + y2) / 2))
                segments.append((row_mid, length))

    rows = set()
    if segments:
        max_len = max(length for _, length in segments)
        thresh = max_len * 0.9

        # only keep rows whose segment is at least thresh long
        for row_mid, length in segments:
            if length >= thresh:
                rows.add(row_mid)

    return sorted(rows)

if __name__=='__main__':

    from pathlib import Path

    img_file = Path("rotated_sample.jpg")
    image = cv2.imread(img_file)
    rows = find_all_longest_horizontal_lines_cv2(
        image=image,
        tolerance=0.5
    )

    print('longest horizontal lines:', rows)