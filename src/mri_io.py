"""
Module I/O & Tiền xử lý ảnh MRI 2D thuần NumPy/OpenCV (KHÔNG phụ thuộc PyTorch):
- Dùng chung cho cả quá trình huấn luyện (`src/dataset.py`), Web App (`app/main_app.py`),
  và Desktop App đóng gói `.exe` offline (`app/desktop_app.py`, nhẹ, không cần cài PyTorch).
- Pipeline chuẩn hóa đồng nhất cho mọi nguồn (.mat 16-bit Figshare, .png, .jpg):
  clip_normalize(1%, 99.5%) -> medianBlur(3) -> brain_bbox(Otsu) -> crop_pad_square(256x256) -> CLAHE -> ImageNet Mean/Std.
"""

from pathlib import Path
from typing import Dict, Optional, Tuple, Union
import cv2
import numpy as np

from src.config import FIGSHARE_LABELS, IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD

MEAN_CHW = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(3, 1, 1)
STD_CHW = np.array(IMAGENET_STD, dtype=np.float32).reshape(3, 1, 1)


def read_image_unicode_gray(path: Union[str, Path]) -> np.ndarray:
    """Đọc ảnh xám (.png, .jpg) an toàn kể cả khi đường dẫn Windows có dấu tiếng Việt."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Không đọc được ảnh MRI tại: {path}")
    return img


def _read_h5_dataset_safe(ds) -> np.ndarray:
    """
    Đọc dataset HDF5 an toàn: dùng đường chuẩn `np.array(ds)`, nếu hệ thống thiếu plugin
    giải nén gzip/deflate trong libhdf5 (gặp trên một số bản Termux Android) thì tự động
    đọc chunk thô qua `read_direct_chunk` và giải nén bằng `zlib` chuẩn của Python.
    """
    try:
        return np.array(ds)
    except OSError:
        import zlib

        out = np.empty(ds.shape, dtype=ds.dtype)
        for slc in ds.iter_chunks():
            offset = tuple(s.start for s in slc)
            _, raw = ds.id.read_direct_chunk(offset)
            chunk_shape = tuple(s.stop - s.start for s in slc)
            expected_bytes = int(np.prod(chunk_shape)) * ds.dtype.itemsize
            data = raw if len(raw) == expected_bytes else zlib.decompress(raw)
            chunk_arr = np.frombuffer(data, dtype=ds.dtype)
            # HDF5 lưu chunk cố định kích thước ds.chunks; cắt đúng vùng hợp lệ ở biên nếu cần
            if chunk_arr.size != int(np.prod(chunk_shape)) and ds.chunks is not None:
                chunk_arr = chunk_arr.reshape(ds.chunks)
                trim = tuple(slice(0, s.stop - s.start) for s in slc)
                out[slc] = chunk_arr[trim]
            else:
                out[slc] = chunk_arr.reshape(chunk_shape)
        return out


def load_figshare_mat(path: Union[str, Path]) -> Tuple[np.ndarray, np.ndarray, Dict[str, str]]:
    """
    Đọc trực tiếp file .mat (HDF5) chuẩn Figshare Brain Tumor Dataset.
    Trả về: (image_float32, mask_uint8_0_255, metadata{'label', 'pid'}).
    """
    import os
    import tempfile

    # Tránh lỗi HDF5 trên Termux Android khi thư mục plugin mặc định không tồn tại
    if not os.environ.get("HDF5_PLUGIN_PATH"):
        os.environ["HDF5_PLUGIN_PATH"] = tempfile.gettempdir()
    import h5py

    with h5py.File(str(path), "r") as f:
        cjdata = f["cjdata"]
        image = _read_h5_dataset_safe(cjdata["image"]).T.astype(np.float32)
        mask = (_read_h5_dataset_safe(cjdata["tumorMask"]).T > 0).astype(np.uint8) * 255
        label_code = int(_read_h5_dataset_safe(cjdata["label"])[0][0])
        pid_arr = _read_h5_dataset_safe(cjdata["PID"]).flatten()
        pid = "".join(chr(int(x)) for x in pid_arr if int(x) > 0)

    meta = {
        "label": FIGSHARE_LABELS.get(label_code, "unknown"),
        "pid": pid or "unknown",
    }
    return image, mask, meta


def read_mri_2d_file(path: Union[str, Path]) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[Dict[str, str]]]:
    """
    Đọc đa định dạng ảnh MRI 2D (.mat Figshare, .png, .jpg, .jpeg).
    Trả về: (image_float32, gt_mask_uint8_hoặc_None, metadata_hoặc_None).
    """
    path = Path(path)
    if path.suffix.lower() == ".mat":
        return load_figshare_mat(path)
    img = read_image_unicode_gray(path)
    return img.astype(np.float32), None, None


def clip_normalize_2d(image: np.ndarray, lo: float = 1.0, hi: float = 99.5) -> np.ndarray:
    """
    Cắt ngoại lai cường độ sáng theo phân vị [lo%, hi%] trên vùng tiền cảnh (pixel > 0)
    rồi chuẩn hóa về ảnh xám 8-bit [0, 255].
    """
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    img_f = image.astype(np.float32)
    fg = img_f[img_f > 0]
    if fg.size == 0:
        return np.zeros(img_f.shape, dtype=np.uint8)
    a, b = np.percentile(fg, [lo, hi])
    if b - a < 1e-6:
        return cv2.normalize(img_f, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    clipped = np.clip(img_f, a, b)
    return ((clipped - a) / (b - a) * 255.0).astype(np.uint8)


def find_brain_bbox_2d(img8: np.ndarray, margin: int = 8) -> Tuple[int, int, int, int]:
    """Tìm khung bao (x0, y0, x1, y1) sát vùng hộp sọ bằng ngưỡng Otsu + đóng hình thái."""
    blur = cv2.GaussianBlur(img8, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    cnts, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = img8.shape[:2]
    if not cnts:
        return 0, 0, w, h
    x, y, bw, bh = cv2.boundingRect(max(cnts, key=cv2.contourArea))
    if bw * bh < 0.05 * h * w:
        return 0, 0, w, h
    return max(x - margin, 0), max(y - margin, 0), min(x + bw + margin, w), min(y + bh + margin, h)


def crop_pad_square_2d(
    arr: np.ndarray,
    box: Tuple[int, int, int, int],
    target_size: Tuple[int, int] = IMAGE_SIZE,
    interpolation: int = cv2.INTER_AREA,
) -> np.ndarray:
    """Cắt theo hộp bao, đệm nền đen thành hình vuông giữ nguyên tỉ lệ rồi resize về target_size."""
    x0, y0, x1, y1 = box
    cropped = arr[y0:y1, x0:x1]
    ch, cw = cropped.shape[:2]
    if ch == 0 or cw == 0:
        return cv2.resize(arr, target_size, interpolation=interpolation)
    side = max(ch, cw)
    square = np.zeros((side, side), dtype=cropped.dtype)
    y_off = (side - ch) // 2
    x_off = (side - cw) // 2
    square[y_off:y_off + ch, x_off:x_off + cw] = cropped
    return cv2.resize(square, target_size, interpolation=interpolation)


def standardize_mri_and_mask_2d(
    image: np.ndarray,
    mask: Optional[np.ndarray] = None,
    target_size: Tuple[int, int] = IMAGE_SIZE,
    crop_brain: bool = True,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Chuẩn hóa đồng bộ ảnh MRI 2D thô (và mặt nạ Mask nếu có) về ảnh xám 8-bit kích thước 256x256:
    clip_normalize(1, 99.5) -> medianBlur(3) -> brain_bbox -> crop_pad_square.
    """
    img8 = clip_normalize_2d(image, lo=1.0, hi=99.5)
    img8 = cv2.medianBlur(img8, 3)

    if crop_brain:
        box = find_brain_bbox_2d(img8, margin=8)
        std_img = crop_pad_square_2d(img8, box, target_size=target_size, interpolation=cv2.INTER_AREA)
        std_mask = None
        if mask is not None:
            mask_u8 = ((mask > 0).astype(np.uint8)) * 255
            std_mask = crop_pad_square_2d(mask_u8, box, target_size=target_size, interpolation=cv2.INTER_NEAREST)
        return std_img, std_mask

    std_img = cv2.resize(img8, target_size, interpolation=cv2.INTER_AREA)
    std_mask = None
    if mask is not None:
        mask_u8 = ((mask > 0).astype(np.uint8)) * 255
        std_mask = cv2.resize(mask_u8, target_size, interpolation=cv2.INTER_NEAREST)
    return std_img, std_mask


def apply_clahe_2d(image_2d: np.ndarray, clip_limit: float = 2.0, tile_grid_size: Tuple[int, int] = (8, 8)) -> np.ndarray:
    """Áp dụng CLAHE 2D và chuyển về RGB 3 kênh (H, W, 3)."""
    if image_2d.ndim == 3:
        gray = cv2.cvtColor(image_2d, cv2.COLOR_BGR2GRAY)
    else:
        gray = image_2d.copy()
    if gray.dtype != np.uint8:
        gray = clip_normalize_2d(gray)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    enhanced = clahe.apply(gray)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)


def preprocess_mri_2d_numpy(
    image: np.ndarray,
    target_size: Tuple[int, int] = IMAGE_SIZE,
    use_clahe: bool = True,
    apply_crop: bool = False,
    normalize_imagenet: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Tiền xử lý 1 ảnh MRI 2D thành mảng float32 (3, H, W) cho PyTorch/ONNX và ảnh RGB uint8 để hiển thị.
    """
    if apply_crop:
        gray, _ = standardize_mri_and_mask_2d(image, mask=None, target_size=target_size, crop_brain=True)
    else:
        if image.ndim == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        if gray.dtype != np.uint8:
            gray = clip_normalize_2d(gray)
        if (gray.shape[1], gray.shape[0]) != target_size:
            gray = cv2.resize(gray, target_size, interpolation=cv2.INTER_AREA)

    processed_rgb = apply_clahe_2d(gray) if use_clahe else cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

    chw = processed_rgb.astype(np.float32).transpose(2, 0, 1) / 255.0
    if normalize_imagenet:
        chw = (chw - MEAN_CHW) / STD_CHW
    return np.ascontiguousarray(chw, dtype=np.float32), processed_rgb


def overlay_mask_contour_np(
    rgb_image: np.ndarray,
    binary_mask: np.ndarray,
    gt_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Vẽ vùng phủ đỏ + viền vàng (AI dự đoán) và viền xanh lá (Mask thật nếu có), thuần OpenCV/NumPy."""
    vis = rgb_image.copy()
    mask_u8 = ((binary_mask > 0).astype(np.uint8)) * 255
    colored = vis.copy()
    colored[mask_u8 > 0] = [255, 60, 60]
    vis = cv2.addWeighted(vis, 0.72, colored, 0.28, 0)

    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, contours, -1, (255, 230, 0), 2)

    if gt_mask is not None:
        gt_u8 = ((gt_mask > 0).astype(np.uint8)) * 255
        gt_contours, _ = cv2.findContours(gt_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, gt_contours, -1, (0, 255, 100), 1)
    return vis


def analyze_tumor_area_np(binary_mask: np.ndarray) -> Dict[str, float]:
    """Tính diện tích khối u (số pixel và % trên lát cắt 256x256), thuần NumPy."""
    mask_bin = (binary_mask > 0).astype(np.uint8)
    tumor_pixels = int(mask_bin.sum())
    total_pixels = int(mask_bin.size)
    ratio = (tumor_pixels / max(1, total_pixels)) * 100.0
    return {
        "tumor_pixels": tumor_pixels,
        "area_ratio_percent": round(ratio, 2),
    }
