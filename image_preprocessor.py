import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Tuple
from utils import track_time


class ImagePreprocessor:
    """
    Image preprocessing utilities for OCR optimization

    Features:
    1. Grayscale conversion
    2. Trim outer white borders
    3. Rotation correction (deskew)
    """

    def __init__(self, trim_margin: int = 5, white_threshold: int = 250):
        """
        Initialize ImagePreprocessor

        Args:
            trim_margin: Margin to keep when trimming borders (pixels)
            white_threshold: Pixel value threshold to consider as white (0-255)
        """
        self.trim_margin = trim_margin
        self.white_threshold = white_threshold

    @staticmethod
    @track_time
    def convert_to_grayscale(image: np.ndarray) -> np.ndarray:
        """
        Convert image to grayscale

        Args:
            image: Input image (BGR or RGB)

        Returns:
            Grayscale image
        """
        if image is None:
            raise ValueError("Input image is None")

        # Check if already grayscale
        if len(image.shape) == 2:
            print("Image is already grayscale")
            return image

        # Convert BGR to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        print(f"Converted to grayscale: {gray.shape}")
        return gray

    @track_time
    def trim_white_border(self, image: np.ndarray, margin: Optional[int] = None) -> np.ndarray:
        """
        Trim white borders from image using Otsu thresholding

        Args:
            image: Input image (BGR or grayscale)
            margin: Override default margin (optional)

        Returns:
            Trimmed image
        """
        if image is None:
            raise ValueError("Input image is None")

        margin = margin if margin is not None else self.trim_margin

        # Convert to grayscale if needed
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        # Otsu thresholding to separate content from background
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Find coordinates of non-white pixels
        coords = cv2.findNonZero(255 - binary)

        if coords is not None:
            x, y, w, h = cv2.boundingRect(coords)

            # Add margin while staying within image bounds
            x = max(0, x - margin)
            y = max(0, y - margin)
            x2 = min(image.shape[1], x + w + 2 * margin)
            y2 = min(image.shape[0], y + h + 2 * margin)

            trimmed = image[y:y2, x:x2]
            print(f"Trimmed from {image.shape[:2]} to {trimmed.shape[:2]}")
            return trimmed

        print("No content found, returning original image")
        return image

    @track_time
    def correct_rotation(
        self,
        image: np.ndarray,
        canny_thresh1: int = 50,
        canny_thresh2: int = 150,
        hough_thresh: int = 100,
        max_gap: int = 5,
        tolerance: float = 0.6
    ) -> Tuple[np.ndarray, float]:
        """
        Correct image rotation using Hough line detection

        Args:
            image: Input image (BGR)
            canny_thresh1: Lower threshold for Canny edge detection
            canny_thresh2: Upper threshold for Canny edge detection
            hough_thresh: Threshold for Hough line detection
            max_gap: Maximum gap between line segments
            tolerance: Minimum line length as ratio of image width

        Returns:
            Tuple of (rotated_image, rotation_angle_degrees)
        """
        if image is None:
            raise ValueError("Input image is None")

        h, w = image.shape[:2]

        # Step 1: Edge detection
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, canny_thresh1, canny_thresh2)

        # Step 2: Detect lines to estimate dominant angle
        orient_min_length = int(w * tolerance)

        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180,
            threshold=hough_thresh,
            minLineLength=orient_min_length,
            maxLineGap=max_gap
        )

        if lines is None:
            print("No lines detected, skipping rotation correction")
            return image, 0.0

        # Step 3: Calculate dominant angle
        angles = []
        for x1, y1, x2, y2 in lines[:, 0]:
            dy = y2 - y1
            dx = x2 - x1
            if dx == 0:
                continue

            rad_angle = np.arctan2(dy, dx)
            angle_deg = np.degrees(rad_angle)

            # Only consider nearly horizontal lines (±45 degrees)
            if abs(angle_deg) < 45:
                angles.append(rad_angle)

        if not angles:
            print("No suitable lines found, skipping rotation correction")
            return image, 0.0

        # Use median to avoid outliers
        median_angle = np.median(angles)
        dominant_angle_deg = np.degrees(median_angle)

        print(f"Detected skew angle: {dominant_angle_deg:.2f} degrees")

        # Step 4: Rotate image to correct skew
        center = (w / 2, h / 2)
        rotation_matrix = cv2.getRotationMatrix2D(center, -dominant_angle_deg, 1.0)

        rotated = cv2.warpAffine(
            image,
            rotation_matrix,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE
        )

        return rotated, dominant_angle_deg

    @track_time
    def preprocess_pipeline(
        self,
        image: np.ndarray,
        *,
        to_grayscale: bool = False,
        trim_border: bool = True,
        correct_skew: bool = True
    ) -> Tuple[np.ndarray, dict]:
        """
        Run full preprocessing pipeline

        Args:
            image: Input image
            to_grayscale: Whether to convert to grayscale
            trim_border: Whether to trim white borders
            correct_skew: Whether to correct rotation

        Returns:
            Tuple of (processed_image, metadata_dict)
        """
        metadata = {
            'original_shape': image.shape,
            'rotation_angle': 0.0,
            'operations': []
        }

        processed = image.copy()

        # 1. Rotation correction (do first to avoid trimming skewed borders)
        if correct_skew and len(image.shape) == 3:
            processed, angle = self.correct_rotation(processed)
            metadata['rotation_angle'] = angle
            metadata['operations'].append('rotation_correction')

        # 2. Trim white borders
        if trim_border:
            processed = self.trim_white_border(processed)
            metadata['operations'].append('trim_border')

        # 3. Grayscale conversion (do last)
        if to_grayscale and len(processed.shape) == 3:
            processed = self.convert_to_grayscale(processed)
            metadata['operations'].append('grayscale')

        metadata['final_shape'] = processed.shape

        return processed, metadata


def preprocess_image_file(
    input_path: Path,
    output_path: Optional[Path] = None,
    **kwargs
) -> Tuple[np.ndarray, dict]:
    """
    Convenience function to preprocess an image file

    Args:
        input_path: Path to input image
        output_path: Path to save processed image (optional)
        **kwargs: Arguments for preprocess_pipeline

    Returns:
        Tuple of (processed_image, metadata)
    """
    # Load image
    image = cv2.imread(str(input_path))
    if image is None:
        raise IOError(f"Could not load image at {input_path}")

    # Preprocess
    preprocessor = ImagePreprocessor()
    processed, metadata = preprocessor.preprocess_pipeline(image, **kwargs)

    # Save if output path provided
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), processed)
        print(f"Saved processed image to {output_path}")

    return processed, metadata


if __name__ == '__main__':
    # Example usage
    input_image_path = Path('src/emart_flier4.jpg')
    output_dir = Path('output_preprocessed')
    output_dir.mkdir(exist_ok=True)

    # Test 1: Full pipeline
    print("\n=== Test 1: Full preprocessing pipeline ===")
    processed, meta = preprocess_image_file(
        input_image_path,
        output_dir / 'full_pipeline.jpg',
        to_grayscale=False,
        trim_border=True,
        correct_skew=True
    )
    print(f"Metadata: {meta}")

    # Test 2: Grayscale only
    print("\n=== Test 2: Grayscale conversion ===")
    preprocessor = ImagePreprocessor()
    img = cv2.imread(str(input_image_path))
    gray = preprocessor.convert_to_grayscale(img)
    cv2.imwrite(str(output_dir / 'grayscale.jpg'), gray)

    # Test 3: Trim border only
    print("\n=== Test 3: Trim border ===")
    trimmed = preprocessor.trim_white_border(img)
    cv2.imwrite(str(output_dir / 'trimmed.jpg'), trimmed)

    # Test 4: Rotation correction on rotated sample
    print("\n=== Test 4: Rotation correction ===")
    rotated_img_path = Path('rotated_sample.jpg')
    if rotated_img_path.exists():
        img_rotated = cv2.imread(str(rotated_img_path))
        corrected, angle = preprocessor.correct_rotation(img_rotated)
        cv2.imwrite(str(output_dir / 'corrected.jpg'), corrected)
        print(f"Corrected rotation by {angle:.2f} degrees")
