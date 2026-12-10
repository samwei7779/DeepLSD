from pathlib import Path
import warnings

import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch

from deeplsd.models.deeplsd_inference import DeepLSD
from deeplsd.geometry.viz_2d import plot_images, plot_lines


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
        'merge': False,  # Whether to merge close-by lines
        'filtering': True,  # Whether to filter out lines based on the DF/AF. Use 'strict' to get an even stricter filtering
        'grad_thresh': 3,
        'grad_nfa': True,  # If True, use the image gradient and the NFA score of LSD to further threshold lines. We recommand using it for easy images, but to turn it off for challenging images (e.g. night, foggy, blurry images)
    }
}

# Load the model
ckpt = ROOT_DIR / 'weights/deeplsd_wireframe.tar'
ckpt = torch.load(str(ckpt), map_location='cpu', weights_only=False)
net = DeepLSD(conf)
net.load_state_dict(ckpt['model'])
net = net.to(device).eval()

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
    output_prefix = image_path.name

    plot_images([img], ['Original'], cmaps='gray')
    fig = plt.gcf()
    original_plot_path = image_output_dir / f'{output_prefix}_original.png'
    fig.savefig(original_plot_path, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved original image plot to {original_plot_path}')

    inputs = {'image': torch.tensor(gray_img, dtype=torch.float, device=device)[None, None] / 255.}
    with torch.no_grad():
        out = net(inputs)
        pred_lines = out['lines'][0]

    plot_images([img], ['DeepLSD lines'], cmaps='gray')
    plot_lines([pred_lines], indices=range(1))
    fig = plt.gcf()
    lines_plot_path = image_output_dir / f'{output_prefix}_lines_plot.png'
    fig.savefig(lines_plot_path, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved line detection plot to {lines_plot_path}')

    lines_to_draw = pred_lines.detach().cpu().numpy() if torch.is_tensor(pred_lines) else np.asarray(pred_lines)
    overlay_img = img.copy()
    line_thickness = max(1, round(img.shape[1] / 900))
    for line in lines_to_draw:
        start = tuple(int(value) for value in np.rint(line[0]))
        end = tuple(int(value) for value in np.rint(line[1]))
        cv2.line(overlay_img, start, end, (255, 165, 0), line_thickness, cv2.LINE_AA)
        cv2.circle(overlay_img, start, line_thickness * 2, (0, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(overlay_img, end, line_thickness * 2, (0, 255, 255), -1, cv2.LINE_AA)

    output_path = image_output_dir / f'{output_prefix}_deeplsd_lines.png'
    if not cv2.imwrite(str(output_path), cv2.cvtColor(overlay_img, cv2.COLOR_RGB2BGR)):
        raise OSError(f'Unable to save rendered image to {output_path}')
    print(f'Saved original-resolution overlay to {output_path} ({img.shape[1]} x {img.shape[0]})')
    print(pred_lines.shape)
