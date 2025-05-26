import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple
from utils import track_time

def _is_white(pixel, threshold=250):
    """
    Checks if a pixel is considered white.
    """
    return np.all(pixel >= threshold)

def find_all_longest_horizontal_lines(image:np.ndarray, tolerance=0.95):
    """
    Finda all horizontal runs (rows) with a nearly longest consecutive sequence of pixels
    with the samle color (ignoring white runs). A run is accepted if its length is at least
    (tolerance * max_run_length)
    """

    height, width = image.shape[:2]
    print(f"Image size: {height = }, {width = }")
    runs: List[Tuple[int,int,int,int]] = [] # (row, start_col, end_col, run_length)

    # Preocess each row in the image
    for i in range(height):
        row = image[i]

        current_start = 0
        current_run = 1

        # Iterate over each column in the image
        for j in range(1, width):
            # check if the current pixel has exactly the same color as the previous pixel
            if np.array_equal(row[j], row[j-1]):
                current_run +=1
            else:
                # Record the run if the pixel is not white and the run is longer than 1 pixel
                if not _is_white(row[j-1]) and current_run > 1:
                    runs.append((i, current_start, j-1, current_run))
                # Reset for the new run
                current_run = 1
                current_start = j

        # Final check at the end of the row
        if not _is_white(row[-1]) and current_run > 1:
            runs.append((i, current_start, width-1, current_run))
    
    # Determin the maximum rn length found
    if not runs:
        return []
    
    max_run = max(run[3] for run in runs)

    # Accept runs 
    candiate_runs = [run for run in runs if run[3] >= max_run * tolerance]

    # Extract unique rows
    longest_rows = sorted({run[0] for run in candiate_runs})
    return longest_rows

def group_lines(lines:list):
    return np.split(lines, np.where(np.diff(lines)>1)[0] + 1)

@track_time
def crop_items(image:np.ndarray, tolerance=0.95):
    h, w = image.shape[:2]
    longest_lines = find_all_longest_horizontal_lines(image=image, tolerance=tolerance)
    line_groups = group_lines(longest_lines)
    boundaries = [0]
    for group in line_groups:
        point = group[0]
        boundaries.append(point)
    boundaries.append(h)

    # crop and save
    output_dir = Path('output_items')
    output_dir.mkdir(exist_ok=True)

    segment_count = 0
    for i in range(len(boundaries) - 1):
        b1, b2 = boundaries[i], boundaries[i+1]
        segment = image[b1:b2, :]
        segment_count +=1
        output_path = output_dir / f'item_{segment_count}.jpg'
        cv2.imwrite(str(output_path), segment)


if __name__=='__main__':
    sample_image_path = Path('output_vertical_half/segment_1/segment_2/left_half.jpg')
    img = cv2.imread(sample_image_path)
    crop_items(image=img)