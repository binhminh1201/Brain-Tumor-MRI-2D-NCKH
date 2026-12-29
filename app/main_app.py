"""
Hệ thống Nguyên mẫu Trực quan Chẩn đoán U não trên ảnh MRI 2D (Giai đoạn 6 - Web App):
Chạy bằng lệnh:
    streamlit run app/main_app.py
Tính năng:
1. Tải ảnh MRI 2D (.png, .jpg, .mat Figshare) hoặc chọn ảnh mẫu từ tập test.
2. Tiền xử lý chuẩn y khoa đồng bộ (clip_normalize 1%-99.5% -> brain_bbox -> crop_pad_square -> CLAHE 2D).
3. Chạy mô hình Đa nhiệm 2D U-Net (bản nhẹ hoặc bản Encoder MobileNetV2) trên CPU/GPU.
4. Hiển thị trực quan 4 khung: Ảnh gốc -> Ảnh chuẩn hóa CLAHE -> Bản đồ nhiệt Grad-CAM -> Viền Khoanh vùng u + Diện tích u.
"""

from pathlib import Path
import sys
import tempfile
import time
import cv2
import numpy as np
import streamlit as st
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.config import CHECKPOINT_DIR, CLASS_LABELS_VI, CLASS_NAMES, IMAGE_SIZE, PROCESSED_DATA_DIR
from src.dataset import preprocess_mri_2d
from src.mri_io import clip_normalize_2d, load_figshare_mat, read_image_unicode_gray, standardize_mri_and_mask_2d
from src.models.unet_2d import LightweightMultiTaskUNet2D, MobileNetV2MultiTaskUNet2D
from src.utils.gradcam import generate_gradcam_2d, overlay_mask_and_contour_2d
from src.utils.metrics import analyze_tumor_geometry_2d


SAMPLES_DIR = ROOT_DIR / "app" / "samples"  # vài ảnh Test đi kèm repo, dùng khi chưa tải bộ dữ liệu
MODELS = {
    "U-Net đa nhiệm, Encoder MobileNetV2": (MobileNetV2MultiTaskUNet2D, "best_seg_mobilenetv2_unet_strongaug.pth"),
    "U-Net đa nhiệm siêu nhẹ": (LightweightMultiTaskUNet2D, "best_seg_light_multitask_unet.pth"),
}


@st.cache_resource
def load_multitask_model(name: str) -> torch.nn.Module:
    model_class, ckpt_name = MODELS[name]
    model = model_class()
    model.load_state_dict(torch.load(CHECKPOINT_DIR / ckpt_name, map_location="cpu", weights_only=True))
    model.eval()
    return model


def main():
    st.set_page_config(page_title="Hệ thống Chẩn đoán U não MRI 2D", layout="wide")
    st.title("Hệ Thống Nguyên Mẫu: Phát Hiện, Khoanh Vùng & Phân Loại U Não Trên Ảnh MRI 2D")
    st.markdown(
        "**Đề tài NCKH:** *Ứng dụng thị giác máy tính và học sâu trong phát hiện, phân loại khối u não trên ảnh MRI 2D*"
    )

    st.sidebar.header("Cấu hình & Đầu vào")
    available = [name for name, (_, ckpt) in MODELS.items() if (CHECKPOINT_DIR / ckpt).exists()]
    if not available:
        st.error("Chưa có mô hình đã huấn luyện trong `outputs/checkpoints/`. Hãy chép file `best_seg_*.pth` vào đó hoặc chạy `python scripts/train_seg.py`.")
        return
    model_name = st.sidebar.selectbox("Mô hình", available)
    use_clahe = st.sidebar.checkbox("Tăng cường tương phản y khoa (CLAHE 2D)", value=True)
    auto_crop_upload = st.sidebar.checkbox("Tự động cắt khung hộp sọ cho ảnh tải lên (Otsu + Pad Square)", value=True)
    seg_threshold = st.sidebar.slider("Ngưỡng khoanh vùng khối u (Threshold)", 0.20, 0.80, 0.50, 0.05)

    uploaded_file = st.sidebar.file_uploader(
        "Tải lên ảnh chụp MRI 2D (.png, .jpg, .mat Figshare)",
        type=["png", "jpg", "jpeg", "mat"],
    )

    sample_root = PROCESSED_DATA_DIR / "segmentation" / "test"
    if not (sample_root / "images").exists():
        sample_root = SAMPLES_DIR
    sample_images = sorted(list((sample_root / "images").glob("*.png")))
    selected_sample = None
    if sample_images:
        sample_names = [p.name for p in sample_images]
        chosen_name = st.sidebar.selectbox("Hoặc chọn ảnh MRI 2D mẫu (tập Test):", sample_names)
        selected_sample = sample_root / "images" / chosen_name

    raw_img = None
    gt_mask = None
    mat_meta = None
    is_raw_upload = False

    if uploaded_file is not None:
        is_raw_upload = True
        if uploaded_file.name.lower().endswith(".mat"):
            with tempfile.NamedTemporaryFile(suffix=".mat", delete=False) as tmp:
                tmp.write(uploaded_file.read())
                tmp_path = Path(tmp.name)
            try:
                raw_img, raw_mask, mat_meta = load_figshare_mat(tmp_path)
            finally:
                tmp_path.unlink(missing_ok=True)
            std_img, std_mask = standardize_mri_and_mask_2d(
                raw_img, mask=raw_mask, target_size=IMAGE_SIZE, crop_brain=auto_crop_upload
            )
            display_orig = clip_normalize_2d(raw_img)
            proc_input_img = std_img
            gt_mask = std_mask
        else:
            file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
            raw_img = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)
            if raw_img is None:
                st.error("Không đọc được ảnh này. Hãy thử file .png hoặc .jpg khác.")
                return
            display_orig = raw_img
            proc_input_img, _ = standardize_mri_and_mask_2d(
                raw_img, mask=None, target_size=IMAGE_SIZE, crop_brain=auto_crop_upload
            )
    elif selected_sample is not None and selected_sample.exists():
        raw_img = read_image_unicode_gray(selected_sample)
        display_orig = raw_img
        proc_input_img = raw_img
        gt_path = sample_root / "masks" / selected_sample.name
        if gt_path.exists():
            gt_mask = read_image_unicode_gray(gt_path)
            gt_mask = cv2.resize(gt_mask, IMAGE_SIZE, interpolation=cv2.INTER_NEAREST)

    if raw_img is None:
        st.info("Vui lòng tải lên ảnh MRI 2D (.png, .jpg, .mat) ở thanh bên trái (hoặc chạy `python scripts/prepare_data.py --download-real`).")
        return

    model = load_multitask_model(model_name)
    tensor_img, processed_rgb = preprocess_mri_2d(
        proc_input_img,
        target_size=IMAGE_SIZE,
        use_clahe=use_clahe,
        apply_crop=False,
        normalize_imagenet=True,
    )
    input_batch = tensor_img.unsqueeze(0)

    t0 = time.perf_counter()
    with torch.no_grad():
        seg_logits, cls_logits = model(input_batch)
        probs_cls = torch.softmax(cls_logits, dim=1)[0].cpu().numpy()
        pred_mask_prob = torch.sigmoid(seg_logits)[0, 0].cpu().numpy()
    latency_ms = (time.perf_counter() - t0) * 1000.0

    pred_class_idx = int(np.argmax(probs_cls))
    pred_class_key = CLASS_NAMES[pred_class_idx]
    pred_label_vi = CLASS_LABELS_VI[pred_class_key]
    confidence = float(probs_cls[pred_class_idx] * 100.0)

    binary_mask = (pred_mask_prob >= seg_threshold).astype(np.uint8)
    dropped_pixels = int(binary_mask.sum()) if pred_class_key == "no_tumor" else 0
    if pred_class_key == "no_tumor":
        binary_mask = np.zeros_like(binary_mask)

    heatmap_rgb, _, _ = generate_gradcam_2d(model, input_batch, target_layer=model.bot)
    gradcam_overlay = cv2.addWeighted(processed_rgb, 0.60, heatmap_rgb, 0.40, 0)

    contour_vis = overlay_mask_and_contour_2d(processed_rgb, binary_mask, gt_mask=gt_mask)
    geom = analyze_tumor_geometry_2d(binary_mask)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.subheader("1. Ảnh MRI 2D Gốc")
        st.image(cv2.resize(display_orig, IMAGE_SIZE), caption="Ảnh đầu vào", width="stretch")
    with col2:
        st.subheader("2. Chuẩn Hóa & CLAHE")
        cap2 = "Crop hộp sọ + CLAHE 2D (256x256)" if (is_raw_upload and auto_crop_upload) else "CLAHE 2D (256x256)"
        st.image(processed_rgb, caption=cap2, width="stretch")
    with col3:
        st.subheader("3. Bản Đồ Nhiệt Grad-CAM")
        st.image(gradcam_overlay, caption="Chỉ tham khảo: bản đồ nhiệt chưa trùng vùng u", width="stretch")
    with col4:
        st.subheader("4. Khoanh Vùng Khối U (U-Net)")
        st.image(contour_vis, caption="Viền Vàng: AI | Viền Xanh: Nhãn thật", width="stretch")

    st.divider()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Kết luận Phân loại", pred_label_vi)
    m2.metric("Độ tin cậy (Confidence)", f"{confidence:.2f}%")
    m3.metric("Diện tích vùng u 2D", f"{geom['tumor_pixels']} px ({geom['area_ratio_percent']}%)")
    m4.metric("Tốc độ suy luận (CPU)", f"{latency_ms:.2f} ms/ảnh")

    if dropped_pixels > 0:
        st.warning(
            f"Hai nhánh của mô hình không thống nhất: nhánh phân loại báo bình thường nhưng nhánh khoanh vùng tô {dropped_pixels} px. "
            "Vùng này đã bị ẩn, cần bác sĩ xem lại ảnh."
        )
    if gt_mask is not None and np.any(gt_mask > 0):
        pred, ref = binary_mask > 0, gt_mask > 0
        st.write(f"Dice so với vùng u bác sĩ vẽ: **{2 * np.sum(pred & ref) / (pred.sum() + ref.sum()):.3f}**")
    ok, png = cv2.imencode(".png", binary_mask * 255)
    if ok:
        st.download_button("Tải mask (.png)", png.tobytes(), "mask.png", "image/png")

    if mat_meta is not None:
        gt_key = mat_meta["label"]
        gt_vi = CLASS_LABELS_VI.get(gt_key, gt_key)
        match_txt = "KHỚP dự đoán" if gt_key == pred_class_key else "CHƯA KHỚP dự đoán"
        st.success(f"Thông tin file Figshare `.mat`: Nhãn bác sĩ = **{gt_vi}** | Mã bệnh nhân (PID) = `{mat_meta['pid']}` → **{match_txt}**")


if __name__ == "__main__":
    main()
