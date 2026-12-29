"""
Module Dataset PyTorch cho ảnh MRI 2D (Giai đoạn 1):
- Tái sử dụng toàn bộ pipeline tiền xử lý chuẩn y khoa từ `src/mri_io.py`
  (clip_normalize 1%-99.5% -> medianBlur -> brain_bbox Otsu -> crop_pad_square -> CLAHE -> ImageNet Mean/Std).
- Dataset cho bài toán Phân loại 4 lớp (Classification) và Khoanh vùng đa nhiệm (2D Segmentation).
"""

from pathlib import Path
from typing import Optional, Tuple
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.config import CLASS_NAMES, IMAGE_SIZE
from src.mri_io import (
    apply_clahe_2d,
    clip_normalize_2d,
    crop_pad_square_2d,
    find_brain_bbox_2d,
    load_figshare_mat,
    preprocess_mri_2d_numpy,
    read_image_unicode_gray,
    read_mri_2d_file,
    standardize_mri_and_mask_2d,
)

__all__ = [
    "apply_clahe_2d",
    "clip_normalize_2d",
    "crop_pad_square_2d",
    "find_brain_bbox_2d",
    "load_figshare_mat",
    "preprocess_mri_2d",
    "read_image_unicode_gray",
    "read_mri_2d_file",
    "standardize_mri_and_mask_2d",
    "BrainMRIClassificationDataset",
    "BrainMRISegmentationDataset",
]


def _apply_random_jpeg_2d(image: np.ndarray, p: float = 0.5, q_low: int = 70, q_high: int = 95) -> np.ndarray:
    """Mô phỏng nén JPEG ngẫu nhiên lúc train để xóa dấu vết khác biệt giữa ảnh .mat (Figshare) và .jpg (Sartaj)."""
    if np.random.rand() >= p:
        return image
    quality = int(np.random.randint(q_low, q_high + 1))
    ok, enc = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return image
    dec = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
    return dec if dec is not None else image


def preprocess_mri_2d(
    image: np.ndarray,
    target_size: Tuple[int, int] = IMAGE_SIZE,
    use_clahe: bool = True,
    apply_crop: bool = False,
    normalize_imagenet: bool = True,
) -> Tuple[torch.Tensor, np.ndarray]:
    """Chuyển đổi ảnh MRI 2D sang Tensor PyTorch (3, H, W) và ảnh RGB hiển thị."""
    chw, processed_rgb = preprocess_mri_2d_numpy(
        image,
        target_size=target_size,
        use_clahe=use_clahe,
        apply_crop=apply_crop,
        normalize_imagenet=normalize_imagenet,
    )
    return torch.from_numpy(chw), processed_rgb


class BrainMRIClassificationDataset(Dataset):
    """Dataset cho bài toán Phân loại 4 lớp u não trên ảnh MRI 2D."""

    def __init__(
        self,
        root_dir: Path,
        image_size: Tuple[int, int] = IMAGE_SIZE,
        use_clahe: bool = True,
        augment: bool = False,
        normalize_imagenet: bool = True,
        cache_in_ram: bool = True,
    ):
        self.root_dir = Path(root_dir)
        self.image_size = image_size
        self.use_clahe = use_clahe
        self.augment = augment
        self.normalize_imagenet = normalize_imagenet
        self.cache_in_ram = cache_in_ram

        self.samples = []
        self._cache = {}
        for label_idx, class_name in enumerate(CLASS_NAMES):
            class_dir = self.root_dir / class_name
            if not class_dir.exists():
                continue
            for ext in ("*.png", "*.jpg", "*.jpeg"):
                for img_path in sorted(class_dir.glob(ext)):
                    idx = len(self.samples)
                    self.samples.append((img_path, label_idx))
                    if self.cache_in_ram:
                        self._cache[idx] = read_image_unicode_gray(img_path)

    def __len__(self) -> int:
        return len(self.samples)

    def _augment_2d(self, image: np.ndarray) -> np.ndarray:
        """Tăng cường dữ liệu 2D (Lật ngang, xoay +-15 độ, biến thiên sáng/tương phản nhẹ chống Data Bias)."""
        if np.random.rand() > 0.5:
            image = cv2.flip(image, 1)
        if np.random.rand() > 0.5:
            angle = np.random.uniform(-15, 15)
            h, w = image.shape[:2]
            mat = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
            image = cv2.warpAffine(image, mat, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        if np.random.rand() > 0.5:
            alpha = np.random.uniform(0.90, 1.10)
            beta = np.random.uniform(-10.0, 10.0)
            fg_mask = image > 0
            aug = np.clip(image.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
            image = np.where(fg_mask, aug, 0).astype(np.uint8)
        image = _apply_random_jpeg_2d(image, p=0.5, q_low=70, q_high=95)
        return image

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img_path, label = self.samples[idx]
        image = self._cache[idx].copy() if idx in self._cache else read_image_unicode_gray(img_path)

        if self.augment:
            image = self._augment_2d(image)

        tensor_img, _ = preprocess_mri_2d(
            image,
            target_size=self.image_size,
            use_clahe=self.use_clahe,
            apply_crop=False,
            normalize_imagenet=self.normalize_imagenet,
        )
        return tensor_img, label


class BrainMRISegmentationDataset(Dataset):
    """Dataset cho bài toán Khoanh vùng khối u 2D (U-Net) kết hợp Phân loại đa nhiệm."""

    def __init__(
        self,
        images_dir: Path,
        masks_dir: Path,
        labels_dict: Optional[dict] = None,
        image_size: Tuple[int, int] = IMAGE_SIZE,
        use_clahe: bool = True,
        augment: bool = False,
        normalize_imagenet: bool = True,
        cache_in_ram: bool = True,
        exclude: Optional[set] = None,
        strong_augment: bool = False,
    ):
        self.images_dir = Path(images_dir)
        self.masks_dir = Path(masks_dir)
        self.labels_dict = labels_dict or {}
        self.image_size = image_size
        self.use_clahe = use_clahe
        self.augment = augment
        self.strong_augment = strong_augment
        self.normalize_imagenet = normalize_imagenet
        self.cache_in_ram = cache_in_ram

        self.image_paths = sorted(list(self.images_dir.glob("*.png")) + list(self.images_dir.glob("*.jpg")))
        if exclude:
            self.image_paths = [p for p in self.image_paths if p.name not in exclude]
        self._cache = {}
        if self.cache_in_ram:
            for idx, img_path in enumerate(self.image_paths):
                mask_path = self.masks_dir / img_path.name
                self._cache[idx] = (read_image_unicode_gray(img_path), read_image_unicode_gray(mask_path))

    def __len__(self) -> int:
        return len(self.image_paths)

    def _augment_pair_2d(self, image: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Biến đổi đồng thời cả Ảnh MRI và Nhãn Mask để không bị lệch vị trí khối u."""
        if np.random.rand() > 0.5:
            image = cv2.flip(image, 1)
            mask = cv2.flip(mask, 1)
        if np.random.rand() > 0.5:
            angle = np.random.uniform(-15, 15)
            h, w = image.shape[:2]
            mat = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
            image = cv2.warpAffine(image, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            mask = cv2.warpAffine(mask, mat, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        if np.random.rand() > 0.5:
            alpha = np.random.uniform(0.90, 1.10)
            beta = np.random.uniform(-10.0, 10.0)
            fg_mask = image > 0
            aug = np.clip(image.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
            image = np.where(fg_mask, aug, 0).astype(np.uint8)
        image = _apply_random_jpeg_2d(image, p=0.5, q_low=70, q_high=95)
        return image, mask

    def _strong_augment_pair_2d(self, image: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Tăng cường mạnh (áp dụng thêm sau _augment_pair_2d): co giãn, tịnh tiến, xoay rộng hơn, gamma và nhiễu Gauss."""
        if np.random.rand() < 0.7:
            h, w = image.shape[:2]
            mat = cv2.getRotationMatrix2D((w / 2, h / 2), np.random.uniform(-15, 15), np.random.uniform(0.8, 1.25))
            mat[:, 2] += np.random.uniform(-0.08, 0.08, 2) * (w, h)
            image = cv2.warpAffine(image, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            mask = cv2.warpAffine(mask, mat, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        if np.random.rand() < 0.5:
            lut = (255.0 * (np.arange(256) / 255.0) ** np.random.uniform(0.7, 1.4)).astype(np.uint8)
            image = cv2.LUT(image, lut)
        if np.random.rand() < 0.3:
            noise = np.random.normal(0.0, np.random.uniform(2, 8), image.shape)
            image = np.where(image > 0, np.clip(image + noise, 0, 255), 0).astype(np.uint8)
        return image, mask

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int]:
        img_path = self.image_paths[idx]
        if idx in self._cache:
            img_raw, mask_raw = self._cache[idx]
            image, mask = img_raw.copy(), mask_raw.copy()
        else:
            mask_path = self.masks_dir / img_path.name
            image = read_image_unicode_gray(img_path)
            mask = read_image_unicode_gray(mask_path)

        if (image.shape[1], image.shape[0]) != self.image_size:
            image = cv2.resize(image, self.image_size, interpolation=cv2.INTER_AREA)
        if (mask.shape[1], mask.shape[0]) != self.image_size:
            mask = cv2.resize(mask, self.image_size, interpolation=cv2.INTER_NEAREST)

        if self.augment:
            image, mask = self._augment_pair_2d(image, mask)
            if self.strong_augment:
                image, mask = self._strong_augment_pair_2d(image, mask)

        tensor_img, _ = preprocess_mri_2d(
            image,
            target_size=self.image_size,
            use_clahe=self.use_clahe,
            apply_crop=False,
            normalize_imagenet=self.normalize_imagenet,
        )

        binary_mask = (mask > 127).astype(np.float32)
        tensor_mask = torch.from_numpy(binary_mask).unsqueeze(0)

        label = self.labels_dict.get(img_path.name, 1)
        return tensor_img, tensor_mask, label
