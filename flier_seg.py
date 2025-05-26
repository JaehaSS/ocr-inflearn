import cv2
from pathlib import Path
import numpy as np
from typing import Literal

# img_path 이미지를 자르려는 경로
# output_dir 나눈 이미지들을 저장할 폴더
# direction  '세로'로 자를지, '가로'로 자를지 선택
# threshold 이 값보다 밝으면 '흰색' 으로 판단
# white_ratio 전체 중 몇 퍼센트가 흰색이면 '빈줄'로 보는 지
# min_gap 빈 줄이 간극이  얼마나 되어야 자를 수 있는 지(픽셀 수)
# min_segment_ratio 잘린 조각이 너무 작으면 버리기 위한 비율

def _trim_white_border_adaptive(img: np.ndarray)->np.ndarray:
    """Otsu thresholding method to determine the optimal threshold """

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    _, bin_img = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    coords = cv2.findNonZero(255 - bin_img)
    if coords is not None:
        x, y, w, h = cv2.boundingRect(coords)
        return img[y:y+h, x:x+w]

    return img


#------------------- Segmenttion based on white lines ------------
# STEP 1: Crop vertical segments w/ white space

def split_by_white_lines(
        img_path:str,
        output_dir: Path,
        direction: Literal['vertical', 'horizontal'] = 'vertical',
        threshold: int = 240,
        white_ratio: float = 0.95,
        min_gap:int = 2, 
        min_segment_ratio:float = 0.1,
        trim_out_before:bool=True,
) -> None:
    # -- Load the image
    img = cv2.imread(img_path)
    if img is None:
        raise IOError(f'Not found an image at {img_path}')

    ### Trim the outer white margin ???
    if trim_out_before:
        img = _trim_white_border_adaptive(img)

    h, w = img.shape[:2]
    print(f'working on image of size (height={h}, width={w})')

    # --- Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, bin_img = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)

    # Convert from [0, 255] -> [0, 1] for easy summation
    binary = bin_img // 255

    # ---- Determine line sums (row-base or column-based) ---
    if direction == 'vertical':
        # sum each column => shape: (w, )
        line_sums = np.sum(binary, axis=0)
        
        # Number of pixels per line is h (since each column has h pixels)
        line_length = h
        dimension_size = w
    else: 
        # direction == 'horizontal'
        # sum each row => shape: (h, )
        line_sums = np.sum(binary, axis=1)
        line_length = w
        dimension_size = h

    # --- Mark which lines are white ---
    # if line_sums[i] >= white_ratio_threshold => consider that line white
    white_count_threshold = int(white_ratio * line_length)
    white_lines = np.where(line_sums >= white_count_threshold)[0]

    # print(white_lines, 'white line counts:\n', len(white_lines))

    #--- Group consecutive white ines ---
    consecutive_groups = np.split(white_lines, np.where(np.diff(white_lines) > 1)[0] + 1)
    valid_groups = [group for group in consecutive_groups if len(group) >= min_gap]
    print(f"{valid_groups = }")

    #--- Build boundaries using midpoints of whie line groups
    boundaries = [0]
    for group in valid_groups:
        midpoint = (group[0] + group[-1]) // 2
        if 0 < midpoint < dimension_size:
            boundaries.append(midpoint)
    boundaries.append(dimension_size)
    boundaries = sorted(set(boundaries)) # DEBUG

    #--- Crop and save segments ---
    output_dir.mkdir(exist_ok=True)
    segment_count = 0
    for i in range(len(boundaries) - 1):
        b1, b2 = boundaries[i], boundaries[i + 1]
        seg_length = b2 - b1

        if seg_length < dimension_size * min_segment_ratio:
            continue

        if direction == 'vertical':
            segment = img[:, b1:b2]
        else:
            # direction == 'horizontal
            segment = img[b1:b2:, :]

        segment_count +=1
        output_path = output_dir / f"segment_{segment_count}.jpg"
        cv2.imwrite(str(output_path), segment)
        print(f"Saved {output_path}: {b1} ~ {b2}")

def crop_head_and_body(src_dir:Path):
    output_root_dir = Path('output_seg')
    output_root_dir.mkdir(exist_ok=True)
    
    for seg in src_dir.glob('segment*.jpg'):
        output_dir = output_root_dir / seg.stem
        output_dir.mkdir(exist_ok=True)
        split_by_white_lines(
            seg,
            output_dir=output_dir,
            direction='horizontal',
            white_ratio=1.0
        )

def _slice_image(img, output_base_dir:Path, image_stem:str):
    heigh, width = img.shape[:2]
    mid_x = width // 2
    left_half = img[:, :mid_x]
    right_half = img[:, mid_x:]

    output_dir = output_base_dir / image_stem
    output_dir.mkdir(exist_ok=True)
    
    output_left_path = output_dir / 'left_half.jpg'
    output_right_path = output_dir / 'right_half.jpg'

    cv2.imwrite(str(output_left_path), left_half)
    cv2.imwrite(str(output_right_path), right_half)

def slice_vertical_halves(input_dir:Path):
    output_root_dir = Path('output_vertical_half')
    output_root_dir.mkdir(exist_ok=True)
    for seg_dir in input_dir.glob('segment*'):
        if seg_dir.is_dir():
            output_sub_dir = output_root_dir / seg_dir.name
            output_sub_dir.mkdir(exist_ok=True)
            for image_path in seg_dir.glob('*.jpg'):
                if image_path.stem == 'segment_1':
                    continue

                image = cv2.imread(image_path)
                if image is None:
                    print('Warnig: Unable to load image {image_path}')

                _slice_image(img=image, output_base_dir=output_sub_dir, image_stem=image_path.stem)

if __name__ == '__main__':
    # image_path = Path('src/emart_flier4.jpg')
    # output_dir = Path('output')
    # split_by_white_lines(
    #     img_path=image_path, 
    #     output_dir=output_dir, 
    #     white_ratio=0.95
    # )

    # crop_head_and_body(src_dir=output_dir)
    slice_vertical_halves(input_dir=Path('output_seg'))