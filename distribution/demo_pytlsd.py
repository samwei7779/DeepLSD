from pathlib import Path
import warnings

import cv2
import numpy as np
from pytlsd import lsd


ROOT_DIR = Path(__file__).resolve().parent
input_dir = ROOT_DIR / 'test_images'
output_dir = ROOT_DIR / 'test_images_output'
image_extensions = {'.bmp', '.jpeg', '.jpg', '.png', '.tif', '.tiff', '.webp'}
image_paths = sorted(
    path for path in input_dir.rglob('*')
    if path.is_file() and path.suffix.lower() in image_extensions
)
if not image_paths:
    raise FileNotFoundError(f'No supported images found in {input_dir}')
output_dir.mkdir(parents=True, exist_ok=True)

for image_path in image_paths:
    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        warnings.warn(f'Unable to read image, skipping: {image_path}', RuntimeWarning)
        continue

    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    gray_img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    segments = lsd(gray_img.astype(np.float64), scale=1.0)
    lines_to_draw = segments[:, :4].reshape(-1, 2, 2)

    relative_parent = image_path.parent.relative_to(input_dir)
    image_output_dir = output_dir / relative_parent
    image_output_dir.mkdir(parents=True, exist_ok=True)
    overlay_img = img.copy()
    line_thickness = max(1, round(img.shape[1] / 900))
    for line in lines_to_draw:
        start = tuple(int(value) for value in np.rint(line[0]))
        end = tuple(int(value) for value in np.rint(line[1]))
        cv2.line(overlay_img, start, end, (255, 165, 0), line_thickness, cv2.LINE_AA)
        cv2.circle(overlay_img, start, line_thickness * 2, (0, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(overlay_img, end, line_thickness * 2, (0, 255, 255), -1, cv2.LINE_AA)

    output_path = image_output_dir / f'{image_path.name}_pytlsd_lines.png'
    if not cv2.imwrite(str(output_path), cv2.cvtColor(overlay_img, cv2.COLOR_RGB2BGR)):
        raise OSError(f'Unable to save rendered image to {output_path}')
    print(f'Saved original-resolution LSD overlay to {output_path} ({img.shape[1]} x {img.shape[0]})')
    print(f'Detected {len(lines_to_draw)} lines')
