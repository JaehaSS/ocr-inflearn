import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple
from utils import track_time

@track_time
def find_all_longest_horizontal_lines_np(image:np.ndarray, tolerance:float=0.95):

    h, w = image.shape[:2]
    print(f"height: {h}, width: {w}")

    # Precompute a 2D mask of white pixels
    white_mask = np.all(image >=250, axis=2)

    # Pack each BGR triplet into one integer for each comparision and performance
    # Bit-wise
    packed = (
        image[...,0].astype(np.uint32) << 16 | \
        image[...,1].astype(np.uint32) << 8 | \
        image[...,2].astype(np.uint32)
    )

    # Collect runs
    runs:List[Tuple[int,int,int,int]] = [] # row, start_col, end_col, length

    # Iterate over height of the image
    for i in range(h):
        row = packed[i]
        white = white_mask[i]

        # Find indices where the pixel value changes
        change_pts = np.nonzero(row[1:] != row[:-1])[0]

        starts = np.concatenate(([0], change_pts + 1))
        ends = np.concatenate((change_pts, [w - 1]))
        lengths = ends - starts + 1

        valid = (lengths > int(w*0.5)) & (~white[starts])

        for s, e, L in zip(starts[valid], ends[valid], lengths[valid]):
            runs.append((i,s,e,L))

    if not runs:
        return []
    
    # Find the very longest run
    runs = np.array(runs, dtype=int)
    max_len = runs[:, 3].max()
    threshold = int(max_len * tolerance)
    
    print(f"{threshold = }")

    # Pick rows with runs >= threshold
    mask = runs[:, 3] >= threshold
    print(f'{runs = }')
    print(f"{mask = }")
    selected_rows = runs[mask, 0]
    print(f"split lines: {selected_rows}")

if __name__ == '__main__':
    
    img_file = Path("output_vertical_half/segment_1/segment_2/left_half.jpg")
    image = cv2.imread(img_file)
    
    find_all_longest_horizontal_lines_np(image=image)