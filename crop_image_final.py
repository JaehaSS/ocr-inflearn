import os
import cv2
import numpy as np
import shutil
from pathlib import Path
from typing import List, Literal
from utils import track_time
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from tqdm import tqdm

class FlierSegmentor:
    def __init__(
        self,
        flier_path: Path,
        temp_root: Path,
        final_output_dir: Path,
        *,
        aspect_threshold_step3: float = 0.65,
        aspect_threshold_step4: float = 0.64,
        trim_margin: int = 5,
    ):
        self.flier_path = flier_path
        self.base_name = flier_path.stem
        self.temp_step1 = temp_root / "step1_vertical"
        self.temp_step2 = temp_root / "step2_horizontal"
        self.temp_step3 = temp_root / "step3_halves"
        self.final_output_dir = final_output_dir
        self.aspect_threshold_step3 = aspect_threshold_step3
        self.aspect_threshold_step4 = aspect_threshold_step4
        self.trim_margin = trim_margin

    def _clear_directory(self, path:Path) -> None:
        """Delete and recreate a directory"""
        if path.exists() and path.is_dir():
            shutil.rmtree(path)
        path.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def ccorret_image_rotation(self,
    ):
        pass
    
    @track_time
    def run_pipeline(self, deskew:bool=False) -> None:
        """Run the full segmentation pipeline across all steps"""
        self._clear_directory(self.temp_step1.parent)
        self._clear_directory(self.final_output_dir)

        if deskew:
            print("Correcting image orientation...")
            original_img = cv2.imread(self.flier_path)
            corrected_img = self.ccorret_image_rotation(original_img)
            corrected_img_path = self.temp_step1.parent / f"{self.base_name}_correct_jpg"
            cv2.imwrite(corrected_img_path, corrected_img)

            self.flier_path = corrected_img_path # update path for subsequent steps

        print("Running step 1: Vertical split ...")
        s1 = self.run_step1_vertical_split()    # columns

        print("Running step 2: Horizontal split ...")
        s2 = self.run_step2_horizontal_split(s1)  # rows
        
        print("Running step 3: Slie or keep ...")
        s3 = self.run_step3_slice_or_keep(s2)     # row halves
        
        print("Running step 4: Crop to items ...")
        self.run_step4_crop_to_items(s3)     # product titles

        print("Pipeline completed successfuly.")

    def run_step1_vertical_split(self) -> List[Path]:
        """Split the original flier into vertical columns"""
        self.temp_step1.mkdir(exist_ok=True)
        return self.split_by_white_lines(
            img_path = self.flier_path,
            output_dir = self.temp_step1,
            direction = 'vertical',
            white_ratio = 0.95,
            name_prefix = f"{self.base_name}_col"
        )
    
    def run_step2_horizontal_split(self, step1_imgs: List[Path]) -> List[Path]:
        """splits each vertical column image into horizontal rows"""
        self.temp_step2.mkdir(parents=True, exist_ok=True)

        out_paths = []

        # Define a partial functin to pass additinal fixed arguments
        worker_func = partial(
            FlierSegmentor._process_single_step2,
            temp_step2=self.temp_step2,
            trim_margin=self.trim_margin
        )

        with ProcessPoolExecutor(max_workers=4) as executor:
            # Start process and display progress
            futures = [
                executor.submit(worker_func, img_path)
                for img_path in step1_imgs
            ]

            for future in tqdm(as_completed(futures), total=len(step1_imgs), desc='Step2(Horizonatal split)'):
                result:List[Path] = future.result()
                out_paths.extend(result)

        return out_paths

    @staticmethod
    def _process_single_step2(img_path:Path, temp_step2:Path, trim_margin: int) -> List[Path]:
        """Helper static method for multiprocessing"""

        out_dir = temp_step2 / img_path.stem
        out_dir.mkdir(parents=True, exist_ok=True)

        return FlierSegmentor.split_by_white_lines(
                img_path = img_path,
                output_dir = out_dir,
                direction = 'horizontal',
                white_ratio = 1,
                trim_margin = trim_margin,
                name_prefix = f"{img_path.stem}_row"
        )

    def run_step3_slice_or_keep(self, step2_imgs: List[Path]) -> List[Path]:
        """Vertically slice rows if narrow, otherwise keep whole"""
        self.temp_step3.mkdir(parents=True, exist_ok=True)

        out_paths = []

        worker_func = partial(
            FlierSegmentor._process_single_step3,
            temp_step3 = self.temp_step3,
            trim_margin = self.trim_margin,
            aspect_threshold_step3 = self.aspect_threshold_step3
        )

        with ProcessPoolExecutor(max_workers=os.cpu_count()) as executor:
            futures = [
                executor.submit(worker_func, img_path)
                for img_path in step2_imgs
            ]
            
            for future in tqdm(as_completed(futures), total=len(step2_imgs), desc='Step3(Slice or keep)'):
                result:List[Path] = future.result()
                out_paths.extend(result)
        return out_paths
    
    @staticmethod
    def _process_single_step3(
        img_path:Path, 
        temp_step3: Path, 
        trim_margin: int, 
        aspect_threshold_step3: float
    ) -> List[Path]:
        """Process a single image for step 3"""
        out_path = []
        image = cv2.imread(img_path)
        if image is None:
            return out_path
        
        image:np.ndarray = FlierSegmentor._trim_white_border_adaptive(image, trim_margin)
        h, w = image.shape[:2]
        aspect_ratio = w / h

        if aspect_ratio < aspect_threshold_step3:
            mid = w // 2
            for i, part in enumerate([image[:, :mid], image[:, mid:]], 1):
                out = temp_step3 / f"{img_path.stem}_half{i}.jpg"
                cv2.imwrite(out, part)
                out_path.append(out)
        else:
            out = temp_step3 / f"{img_path.stem}_whole.jpg"
            cv2.imwrite(out, image)
            out_path.append(out)
        return out_path

    def run_step4_crop_to_items(self, step3_imgs: List[Path]) -> None:
        """Crop each row(whole) or half into item-level horizontal blocks(parallel)"""
        self.final_output_dir.mkdir(parents=True, exist_ok=True)

        worker_func = partial(
            FlierSegmentor._process_single_step4,
            final_output_dir = self.final_output_dir,
            aspect_threshold_step4 = self.aspect_threshold_step4
        )
        
        with ProcessPoolExecutor(max_workers=os.cpu_count()) as executor:
            futures = [
                executor.submit(worker_func, img_path)
                for img_path in step3_imgs
            ]
            
            for _ in tqdm(as_completed(futures), total=len(step3_imgs), desc='Step4(Crop to items)'):
                pass

    @staticmethod
    def _process_single_step4(img_path:Path, final_output_dir:Path, aspect_threshold_step4: float) -> None:
        image:np.ndarray = cv2.imread(img_path)
        if image is None:
            return
        
        h, w = image.shape[:2]
        aspect_ratio = w / h
        if aspect_ratio < aspect_threshold_step4:
            segments = FlierSegmentor._crop_vertical_single_into_segments_return(img_path)
            for i, seg in enumerate(segments):
                if seg.size == 0:
                    continue
                out_path = final_output_dir / f"{img_path.stem}_item_{i}.jpg"
                cv2.imwrite(out_path, seg)
        else:
            cv2.imwrite(out_path, image)
    
    @staticmethod
    def split_by_white_lines(
        img_path: Path,
        output_dir: Path,
        direction: Literal['vertical', 'horizontal'] = 'vertical',
        threshold: int = 240,
        white_ratio = 0.95,
        min_gap: int = 2,
        trim_outer_border:bool = True,
        trim_margin: int = 5,
        min_segment_ratio: float = 0.1,
        name_prefix: str = "segment"
    ) -> List[Path]:
        """Split an image into sub-images based on vertical or horizontal white lines"""
        img:np.ndarray = cv2.imread(img_path)
        if img is None:
            raise IOError(f'Could not load image at {img_path}')
        
        if trim_outer_border:
            img = FlierSegmentor._trim_white_border_adaptive(img, trim_margin)
        
        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, bin_img = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
        binary = bin_img // 255 # [0, 255] > [0, 1]

        # Sum pixel values along lines ( columns for vertical, rows for horizontal)
        line_sums = np.sum(binary, axis=0 if direction == 'vertical' else 1)
        line_length = h if direction == 'vertical' else w
        dimension_size = w if direction == 'vertical' else h
        
        # Identify all positions where line is mostly line
        white_threshold = int(white_ratio * line_length)
        white_lines = np.where(line_sums >= white_threshold)[0]

        #--- Group consecutie white lines ---
        consective_groups = np.split(white_lines, np.where(np.diff(white_lines) > 1)[0] + 1)
        valid_groups = [group for group in consective_groups if len(group) >= min_gap]

        #--- Build bounaries using midpoints of white line groups
        boundaries = [0]
        for group in valid_groups:
            midpoint = (group[0] + group[-1]) // 2
            if 0 < midpoint < dimension_size:
                boundaries.append(midpoint)
        boundaries.append(dimension_size)
        boundaries = sorted(set(boundaries))

        print(f"{boundaries = }")

        #--- Crop and save segments
        output_dir.mkdir(parents=True, exist_ok=True)
        segment_count = 0
        out_paths = []
        for i in range(len(boundaries) - 1):
            b1, b2 = boundaries[i], boundaries[i+1]
            seg_length = b2 - b1

            if seg_length < dimension_size * min_segment_ratio:
                continue

            segment = img[:, b1:b2] if direction == 'vertical' else img[b1:b2 :]
            segment_count +=1
            out = output_dir / f'{name_prefix}_{segment_count:02d}.jpg'
            cv2.imwrite(out, segment)
            out_paths.append(out)
        return out_paths

    @staticmethod
    def _trim_white_border_adaptive(img:np.ndarray, margin: int = 0) -> np.ndarray:
        """Static helper method to trim white borders around non-white content"""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, bin_img = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        coords = cv2.findNonZero(255 - bin_img)
        if coords is not None:
            x, y, w, h = cv2.boundingRect(coords)
            x = max(0, x - margin)
            y = max(0, y - margin)
            x2 = min(img.shape[1], x + w + 2*margin)
            y2 = min(img.shape[0], y + h + 2*margin)
            return img[y:y2, x:x2]
        return img
    
    @staticmethod
    def _crop_vertical_single_into_segments_return(image_path:Path) -> List[np.ndarray]:
        """Static helper to load an image and return horizontal segments"""
        image = cv2.imread(image_path)
        if image is None:
            return []
        longest_lines = FlierSegmentor.find_all_longest_horizontal_lines(image, tolerance=0.97, image_path=image_path)
        grouped_lines = FlierSegmentor._group_line_rows(longest_lines, group_threshold=1)
        return FlierSegmentor._crop_image_into_segments(image, grouped_lines)
    
    @staticmethod
    def find_all_longest_horizontal_lines(image, tolerance=0.95, **kwargs) -> List[int]:
        """Static method to find horizontal rows with long consistent color runs"""
        h, w = image.shape[:2]
        runs = []
        for i in range(h):
            row = image[i]
            current_run = 1
            current_start = 0
            for j in range(1, w):
                if np.array_equal(row[j], row[j-1]):
                    current_run +=1
                else:
                    if not FlierSegmentor._is_white(row[j-1]) and current_run > 1:
                        runs.append((i, current_start, j-1, current_run))
                    current_run = 1
                    current_start = j
            if not FlierSegmentor._is_white(row[-1]) and current_run > 1:
                runs.append((i, current_start, w-1, current_run))
        
        if not runs:
            return []
        max_run= max(run[3] for run in runs)
        candiate_runs = [run for run in runs if run[3] >= max_run * tolerance]
        print(f"{kwargs.get('image_path').name}({image.shape[:2]}, {max_run = })")
        return sorted({run[0] for run in candiate_runs})

    @staticmethod
    def _group_line_rows(lines: List[int], group_threshold:int=1) -> List[int]:
        """Static method to group nearby horizontal line postions"""
        if not lines:
            return []

        grouped = []
        current_group = [lines[0]] # start with the firt row

        for row in lines[1:]:
            if row - current_group[-1] <= group_threshold:
                # Row is close engouth to the last one, include it in the group
                current_group.append(row)
            else:
                grouped.append(current_group[0])
                current_group = [row]
        
        # Append the last group's representative row
        grouped.append(current_group[0])
        return grouped

    @staticmethod
    def _crop_image_into_segments(image, lines:List[int]) -> List[np.ndarray]:
        """static method to crop an image horizontally into segments"""
        segments = []
        height = image.shape[0]
        if lines:
            # Segment above the first detected horizontal line
            if lines[0] > 0:
                segments.append(image[0:lines[0], :])
            
            # Segment between every pair of consecutive lines
            for i in range(len(lines) -1):
                start = lines[i] + 1 # exclude the horizontal line itself
                end = lines[i + 1] # up to the next line (not inclusive)
                if start < end:
                    segments.append(image[start:end, :])
            
            # Segment below the last line
            if lines[-1] < height - 1:
                segments.append(image[lines[-1] + 1: height, :])

        else:
            # No horizontal lines detected - treat the entire image as one semgnet
            segments.append(image)
        return segments

    @staticmethod
    def _is_white(pixel, threshold=250):
        """Check if a BGR pixel is white above a given threshold"""
        return np.all(pixel >= threshold)
    

if __name__ == '__main__':
    seg = FlierSegmentor(
        flier_path      = Path('src/emart_flier4.jpg'),
        temp_root       = Path('tmp_output'),
        final_output_dir= Path('tmp_output/items_flat'),
        trim_margin=5
    )

    seg.run_pipeline()