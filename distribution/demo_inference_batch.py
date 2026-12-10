from collections import Counter
from pathlib import Path
import warnings

import numpy as np
import cv2
import torch

from deeplsd.models.deeplsd_inference import DeepLSD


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

# Model config
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
conf = {
    'detect_lines': True,  # Whether to detect lines or only DF/AF
    'line_detection_params': {
        'merge': True,  # Whether to merge close-by lines
        'filtering': True,  # Whether to filter out lines based on the DF/AF. Use 'strict' to get an even stricter filtering
        'grad_thresh': 3,
        'grad_nfa': True,  # If True, use the image gradient and the NFA score of LSD to further threshold lines. We recommand using it for easy images, but to turn it off for challenging images (e.g. night, foggy, blurry images)
    }
}
y_axis_positions = (0.1, 0.15, 0.2, 0.25, 0.3, 0.35)
sub_height = 50
line_min_vertical_span_ratio = 0.95
line_dedup_threshold = 4

def remove_duplicate_lines(lines, threshold):
    unique_lines = []
    for line in lines:
        duplicate = any(
            np.all(np.linalg.norm(line - kept, axis=1) <= threshold)
            or np.all(np.linalg.norm(line - kept[::-1], axis=1) <= threshold)
            for kept in unique_lines
        )
        if not duplicate:
            unique_lines.append(line)
    return np.asarray(unique_lines, dtype=lines.dtype).reshape(-1, 2, 2)


def x_distribution_score(lines, image_width):
    if len(lines) == 0:
        return float('inf')
    centers = np.sort(lines[:, :, 0].mean(axis=1))
    centers = np.clip(centers, 0, image_width - 1)
    gaps = np.diff(np.concatenate(([0.0], centers, [image_width - 1.0])))
    mean_gap = gaps.mean()
    return float(gaps.std() / mean_gap) if mean_gap > 0 else 0.0


# Load the model
ckpt = ROOT_DIR / 'weights/deeplsd_wireframe.tar'
ckpt = torch.load(str(ckpt), map_location='cpu', weights_only=False)
net = DeepLSD(conf)
net.load_state_dict(ckpt['model'])
net = net.to(device).eval()

line_count_frequencies = Counter()
for image_path in image_paths:
    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        warnings.warn(f'Unable to read image, skipping: {image_path}', RuntimeWarning)
        continue

    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    gray_img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    relative_parent = image_path.parent.relative_to(input_dir)
    image_output_dir = output_dir / relative_parent
    image_output_dir.mkdir(parents=True, exist_ok=True)

    candidate_results = []
    for candidate_y_axis_position in y_axis_positions:
        crop_y_start = int(candidate_y_axis_position * gray_img.shape[0])
        inference_img = gray_img[crop_y_start:crop_y_start + sub_height, :]
        inputs = {
            'image': torch.tensor(inference_img, dtype=torch.float, device=device)[None, None] / 255.
        }
        with torch.no_grad():
            out = net(inputs)
            pred_lines = out['lines'][0]

        lines_to_draw = (
            pred_lines.detach().cpu().numpy()
            if torch.is_tensor(pred_lines)
            else np.asarray(pred_lines)
        )
        endpoint_y = lines_to_draw[:, :, 1]
        vertical_span = np.abs(endpoint_y[:, 0] - endpoint_y[:, 1])
        lines_to_draw = lines_to_draw[
            vertical_span >= inference_img.shape[0] * line_min_vertical_span_ratio
        ]
        lines_to_draw = remove_duplicate_lines(lines_to_draw, line_dedup_threshold)
        score = x_distribution_score(lines_to_draw, gray_img.shape[1])
        candidate_results.append((
            score,
            -len(lines_to_draw),
            candidate_y_axis_position,
            crop_y_start,
            inference_img.shape[0],
            lines_to_draw,
        ))

    (
        _,
        _,
        selected_y_axis_position,
        crop_y_start,
        inference_height,
        lines_to_draw,
    ) = min(candidate_results, key=lambda result: result[:2])

    overlay_img = img.copy()
    line_thickness = max(1, round(img.shape[1] / 900))
    for line in lines_to_draw:
        start = (int(np.rint(line[0, 0])), int(np.rint(line[0, 1] + crop_y_start)))
        end = (int(np.rint(line[1, 0])), int(np.rint(line[1, 1] + crop_y_start)))
        cv2.line(overlay_img, start, end, (255, 165, 0), line_thickness, cv2.LINE_AA)
        cv2.circle(overlay_img, start, line_thickness * 2, (0, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(overlay_img, end, line_thickness * 2, (0, 255, 255), -1, cv2.LINE_AA)

    line_count_text = f'lines: {len(lines_to_draw)}'
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.3, min(0.8, img.shape[1] / 800))
    font_thickness = max(1, round(font_scale * 2))
    (text_width, text_height), baseline = cv2.getTextSize(
        line_count_text, font, font_scale, font_thickness)
    margin = max(4, round(img.shape[1] / 100))
    text_x = max(0, img.shape[1] - text_width - margin)
    text_y = crop_y_start + (
        inference_height + text_height - baseline
    ) // 2
    text_y = min(max(text_height, text_y), img.shape[0] - baseline)
    cv2.putText(
        overlay_img, line_count_text, (text_x, text_y), font, font_scale,
        (0, 0, 0), font_thickness + 2, cv2.LINE_AA)
    cv2.putText(
        overlay_img, line_count_text, (text_x, text_y), font, font_scale,
        (255, 255, 0), font_thickness, cv2.LINE_AA)

    output_path = image_output_dir / f'{len(lines_to_draw)}_{image_path.stem}.jpg'
    if not cv2.imwrite(str(output_path), cv2.cvtColor(overlay_img, cv2.COLOR_RGB2BGR)):
        raise OSError(f'Unable to save rendered image to {output_path}')
    line_count_frequencies[len(lines_to_draw)] += 1
    print(f'Saved original-resolution overlay to {output_path} ({img.shape[1]} x {img.shape[0]})')
    print(
        f'Selected y_axis_position: {selected_y_axis_position:.2f}; '
        f'filtered line count: {len(lines_to_draw)}'
    )

print('Final line-count statistics:')
for line_count, image_count in sorted(line_count_frequencies.items()):
    print(f'{line_count}有{image_count}个')
