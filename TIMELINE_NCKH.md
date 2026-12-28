# 📅 TIMELINE & NHẬT KÝ NGHIÊN CỨU KHOA HỌC (NCKH)
**Tên đề tài:** *Nghiên cứu ứng dụng thị giác máy tính và học sâu trong phát hiện, phân loại khối u não trên ảnh MRI* (Tên rút gọn: *Ứng dụng học sâu trong phát hiện và phân loại u não trên ảnh chụp cộng hưởng từ MRI*)  
**Cấp quản lý:** Đề tài NCKH & Bài báo khoa học cấp Trường Đại học  
**Quy mô nhóm:** 02 thành viên (Triển khai qua Git & Python `.venv`, không dùng Docker)  
**Đối tượng dữ liệu:** 100% Ảnh chụp cộng hưởng từ **MRI 2D cắt lát** ($256 \times 256$ pixels)

---

## 📌 I. TỔNG QUAN NỀN TẢNG KỸ THUẬT (TỪ CƠ BẢN NHẤT - DÙNG ĐỂ VIẾT BÁO CÁO)

Để thuận tiện cho việc viết chương *Cơ sở lý thuyết* và *Phương pháp đề xuất* trong báo cáo tổng kết cuối kỳ, dưới đây là lý giải từ gốc rễ vì sao nhóm lựa chọn từng thành phần kỹ thuật:

1. **Vì sao chọn Ảnh MRI 2D ($256 \times 256$) thay vì 3D?**
   - Trong thực tế khám chữa bệnh ban đầu và mục tiêu chạy trên **thiết bị cấu hình hạn chế**, dữ liệu lát cắt 2D giúp giảm hàng chục lần khối lượng tính toán so với khối 3D Voxel.
   - Kích thước $256 \times 256$ giữ được trọn vẹn ranh giới mô mềm của khối u nhưng chỉ mất vài chục mili-giây để suy luận trên CPU thông thường.
2. **Vì sao dùng thuật toán tiền xử lý CLAHE 2D?**
   - Ảnh MRI thô thường có độ tương phản không đồng đều giữa các máy chụp. Thuật toán *Contrast Limited Adaptive Histogram Equalization (CLAHE)* chia ảnh 2D thành các ô lưới nhỏ ($8 \times 8$) để cân bằng sáng cục bộ, giúp ranh giới giữa vùng u và nhu mô não lành hiện lên sắc nét trước khi đưa vào mạng học sâu.
3. **Vì sao kết hợp mạng CNN 2D và U-Net 2D (Lightweight Multi-Task U-Net)?**
   - **CNN (Convolutional Neural Network):** Giỏi trích xuất đặc trưng để trả lời câu hỏi *"Ảnh này thuộc loại u nào trong 4 loại: Bình thường, Glioma, Meningioma, Pituitary?"* (Mục tiêu Accuracy > 90%).
   - **U-Net 2D:** Có cấu trúc đối xứng hình chữ U (Encoder thu nhỏ ảnh lấy ngữ cảnh - Decoder phóng to ảnh khôi phục vị trí + đường nối tắt *Skip Connections* giữ chi tiết biên) để trả lời câu hỏi *"Khối u nằm ở những pixel nào và diện tích bao nhiêu?"*.
   - **Điểm mới tối ưu của đề tài:** Thay vì dùng phép tích chập thường nặng nề, nhóm sử dụng **Tích chập tách chiều (Depthwise Separable Convolution 2D)** kết hợp nhánh phân loại ngay tại đáy chữ U (*Bottleneck*), tạo ra mô hình đa nhiệm siêu nhẹ.
4. **Vì sao xuất mô hình sang chuẩn trung gian ONNX (`.onnx`)?**
   - Giúp tách rời quá trình huấn luyện (bằng PyTorch trên máy có GPU) và quá trình triển khai (chạy bằng `ONNX Runtime` trên bất kỳ máy tính CPU yếu hoặc thiết bị biên nào mà không cần cài đặt bộ thư viện PyTorch nặng nề).

---

## 🕒 II. NHẬT KÝ TIẾN ĐỘ THEO TỪNG PHIÊN LÀM VIỆC (PROJECT TIMELINE)

### 🔹 PHIÊN 1 (Ngày 24/10/2026): Định hình Đề tài, Thiết kế Kiến trúc 2D & Khởi tạo Mã nguồn Cốt lõi

#### 1. Những gì ĐÃ LÀM ĐƯỢC (Completed ✅)
- Xác lập mục tiêu & phạm vi nghiên cứu: Tập trung 100% vào **ảnh MRI 2D** ($256 \times 256$) với 4 lớp phân loại (*No tumor, Glioma, Meningioma, Pituitary*) và phân đoạn mặt nạ nhị phân (*Binary Segmentation Mask*).
- Khảo sát phần cứng máy Local số 1: Phát hiện GPU rời **NVIDIA Quadro T1000** hỗ trợ CUDA.
- Xây dựng hoàn chỉnh bộ khung mã nguồn tại `d:\ComputerVision` (`src/`, `scripts/`, `app/`) kèm quy tắc dự án [GEMINI.md](file:///d:/ComputerVision/GEMINI.md) và hướng dẫn nhóm 2 người [README.md](file:///d:/ComputerVision/README.md).

---

### 🔹 PHIÊN 2 (Ngày 24/10/2026): Hoàn tất Cài đặt Môi trường Local (`.venv` + CUDA), Kiểm thử Pipeline 2D & Đo Benchmark CPU/ONNX Đầu Tiên

#### 1. Những gì ĐÃ LÀM ĐƯỢC (Completed ✅)
- Hoàn tất cài đặt môi trường ảo `.venv` (Python 3.11), `torch-2.5.1+cu121` kết nối trực tiếp với card rời **NVIDIA Quadro T1000** (`CUDA available: True`) và toàn bộ các gói trong `requirements.txt`.
- Bổ sung cấu hình `sys.stdout.reconfigure(encoding="utf-8")` vào [src/config.py](file:///d:/ComputerVision/src/config.py#L9-L12) giúp Terminal Windows hiển thị tiếng Việt có dấu mượt mà.
- Thu thập **Bảng kết quả Thực nghiệm Benchmark Tối ưu hóa Mô hình 2D trên CPU** ([outputs/tables/benchmark_results.csv](file:///d:/ComputerVision/outputs/tables/benchmark_results.csv)):

| Mô hình 2D ($256 \times 256$) | Định dạng | Số tham số (Triệu) | Dung lượng (MB) | Thời gian CPU (ms/ảnh) | Tốc độ (FPS) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Standard 2D U-Net (Baseline Nặng)** | PyTorch / ONNX (FP32) | 31.038 M | 118.37 MB | 478.63 ms | 2.1 FPS |
| **Lightweight Multi-Task 2D U-Net (Đề xuất)** | PyTorch / ONNX (FP32) | **0.990 M** | **3.76 MB** | **36.35 ms** | **27.5 FPS** |
| **Lightweight Multi-Task 2D U-Net [Nén INT8]** | ONNX Quantized (INT8) | **0.990 M** | **1.03 MB** | 148.23 ms | 6.7 FPS |
| **MobileNetV2 2D Classifier** | PyTorch / ONNX (FP32) | 2.229 M | 8.43 MB | **4.86 ms** | **205.9 FPS** |
| **MobileNetV2 2D Classifier [Nén INT8]** | ONNX Quantized (INT8) | 2.229 M | **2.26 MB** | 37.72 ms | 26.5 FPS |
| **Basic 4-Layer 2D CNN** | PyTorch / ONNX (FP32) | 0.390 M | 1.49 MB | 8.38 ms | 119.4 FPS |

---

### 🔹 PHIÊN 3 (Ngày 24/10/2026): Tải, Giải Nén & Chuẩn Hóa Bộ Dữ Liệu MRI 2D Bệnh Nhân Thật (Figshare + Sartaj — 3.564 Ảnh & Mask)

#### 1. Những gì ĐÃ LÀM ĐƯỢC (Completed ✅)
- **Nâng cấp kịch bản [scripts/prepare_data.py](file:///d:/ComputerVision/scripts/prepare_data.py) với chế độ `--download-real`:**
  - Tự động tải 4 gói dữ liệu y khoa chuẩn quốc tế **Figshare Brain Tumor Dataset (Jun Cheng et al., ID: 1512427)** gồm **3.064 hồ sơ bệnh án `.mat` (HDF5)** chụp từ 233 bệnh nhân tại Bệnh viện Nanfang và Bệnh viện Đa khoa Đại học Y Thiên Tân.
  - Tự động tải bổ sung **500 ảnh MRI 2D não bình thường (`no_tumor`)** từ bộ dữ liệu **Sartaj Brain Tumor MRI Classification Dataset**.
- **Tiền xử lý & Chia tập chống rò rỉ dữ liệu theo Mã bệnh nhân (`PID` - Patient-level Split):**
  - Giải nén ma trận ảnh MRI 16-bit sang ảnh `.png` 8-bit chuẩn hóa $256 \times 256$ và mặt nạ khoanh vùng khối u nhị phân (`0` và `255`) do bác sĩ chẩn đoán hình ảnh vẽ tay.
  - Đọc trực tiếp trường `cjdata.PID` (Mã bệnh nhân) trong từng file `.mat` để đảm bảo **tất cả các lát cắt MRI của cùng 1 bệnh nhân chỉ nằm ở duy nhất 1 tập** (`Train`, `Val` hoặc `Test`), loại bỏ hoàn toàn hiện tượng rò rỉ dữ liệu (*Data Leakage*) — điểm cộng rất lớn về phương pháp luận khi viết bài báo khoa học.
- **Bảng Thống kê Phân bố Bộ dữ liệu MRI 2D Thật ([data/splits/dataset_summary.json](file:///d:/ComputerVision/data/splits/dataset_summary.json)):**

| Tập dữ liệu (Split) | Bình thường (`no_tumor`) | U thần kinh đệm (`glioma`) | U màng não (`meningioma`) | U tuyến yên (`pituitary`) | **Tổng số ảnh & Mask 2D** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Huấn luyện (Train ~70%)** | 350 | 1.044 | 536 | 644 | **2.574 ảnh** |
| **Kiểm thử (Val ~15%)** | 75 | 176 | 96 | 138 | **485 ảnh** |
| **Đánh giá độc lập (Test ~15%)** | 75 | 206 | 76 | 148 | **505 ảnh** |
| **TỔNG CỘNG** | **500** | **1.426** | **708** | **930** | **3.564 ảnh & Mask** |

#### 2. Những gì ĐANG TRIỂN KHAI (In Progress 🔄)
- Chuẩn bị bước vào **Giai đoạn 2 & 3**: Huấn luyện chính thức các mô hình Phân loại CNN 2D (`BasicCNN2D`, `MobileNetV2`, `ResNet18`) và mô hình Khoanh vùng đa nhiệm (`LightweightMultiTaskUNet2D`, `StandardUNet2D`) trên **3.564 ảnh MRI 2D bệnh nhân thật** bằng GPU **NVIDIA Quadro T1000**.

#### 3. Những gì CHƯA LÀM ĐƯỢC / KẾ HOẠCH TIẾP THEO (Pending / Backlog ⏳)
- [ ] **Giai đoạn 2 (Huấn luyện Phân loại 2D trên dữ liệu thật):** Chạy `scripts/train_cls.py` trên 3.564 ảnh thật để đạt mục tiêu **Accuracy > 90%** trên tập Test (505 ảnh độc lập), lưu trọng số tốt nhất và xuất bảng Precision, Recall, F1-Score.
- [ ] **Giai đoạn 3 & 4 (Huấn luyện Khoanh vùng & Đa nhiệm 2D U-Net trên dữ liệu thật):** Chạy `scripts/train_seg.py` trên 3.564 cặp ảnh & Mask bác sĩ vẽ để đạt **Dice Score > 80%**, tích hợp đo diện tích u và bản đồ nhiệt Grad-CAM.
- [ ] **Giai đoạn 5 (Xuất trọng số ONNX đã huấn luyện):** Cập nhật file `.onnx` với trọng số đã học từ dữ liệu thật.
- [ ] **Giai đoạn 6 (Nguyên mẫu & Viết Báo cáo):** Chạy giao diện `streamlit run app/main_app.py` chẩn đoán trên ảnh MRI bệnh nhân thật và hoàn thiện Bài báo NCKH cấp trường.

---

### 🔹 PHIÊN 4 (Ngày 03/11/2026): Họp Định Hướng Với Giảng Viên Hướng Dẫn (GVHD) — Chốt Lộ Trình 4 Tháng, Bài Toán "Điểm Vàng" Nén Mô Hình & Hướng Mở Rộng Federated Learning

#### 1. Những gì ĐÃ LÀM ĐƯỢC (Completed ✅)
- **Họp trực tiếp với Giảng viên hướng dẫn và thống nhất 5 định hướng cốt lõi:**
  1. **Về Dữ liệu (Dataset & Bias):**
     - Thầy xác nhận bộ dữ liệu **>3.000 ảnh MRI 2D** (hiện nhóm đã chuẩn hóa **3.564 ảnh & Mask** từ Figshare + Sartaj) là **đủ lớn và phù hợp** để thực hiện đề tài (vì xin dữ liệu bệnh viện thực tế tại Việt Nam vướng rào cản pháp lý và quyền riêng tư bệnh nhân).
     - **Góc nhìn học thuật bổ sung vào báo cáo:** Cần phân tích hiện tượng **Data Bias (Thiên lệch dữ liệu)** khi huấn luyện trên các bộ dữ liệu chuẩn công khai (Benchmark) so với dữ liệu thực tế đa nguồn.
  2. **Về Trọng tâm Nghiên cứu (CNN / U-Net & Tìm "Điểm vàng" khi Nén mô hình):**
     - Phần cốt lõi quan trọng nhất là **huấn luyện mô hình nhận diện (CNN/U-Net)** và **tối ưu hóa/nén bộ tham số (`state_dict`)** cho thiết bị biên.
     - Khi nén mô hình (giảm số lượng tham số hoặc gộp/lượng tử hóa tham số), mô hình sẽ mất đi một số đặc trưng (*features*) dẫn đến giảm độ chính xác. Nhiệm vụ thực nghiệm của nhóm là tìm ra **"Điểm vàng" (Sweet Spot / Trade-off)**: Nén dung lượng giảm 3–4 lần (hoặc >90%) nhưng độ chính xác chỉ giảm rất ít (vẫn giữ ở mức cao >80%–90%), không bị suy giảm đột ngột.
  3. **Về Hướng mở rộng tiềm năng (Federated Learning - Học liên kết trên thiết bị biên):**
     - Thầy gợi ý nếu nhóm làm xong sớm phần cốt lõi, có thể mở rộng thêm mô hình **Federated Learning (FL)** hoặc **Hierarchical FL (Học liên kết phân cấp: Worker thiết bị biên $\rightarrow$ Hub bệnh viện khu vực $\rightarrow$ Aggregator trung tâm)**.
     - *Bản chất:* Các bệnh viện không cần gửi ảnh MRI bệnh nhân đi (đảm bảo bảo mật y tế), mà chỉ gửi **bộ tham số mô hình (`state_dict`)** đã học tại thiết bị biên về máy chủ `Aggregator` để tính trung bình cộng có trọng số (**FedAvg**) theo chu kỳ (ngày/tuần), giúp cập nhật mô hình tổng ngày càng thông minh hơn.
  4. **Về Mốc thời gian (Timeline tổng thể 4–5 tháng):**
     - **Tháng 11/2026 – Đầu tháng 03/2027 (4 tháng):** Nắm vững lý thuyết căn bản, hoàn thành huấn luyện mô hình, tìm điểm vàng nén mô hình và ra toàn bộ kết quả thực nghiệm.
     - **Tháng 03/2027 – Tháng 04, 05/2027 (1–2 tháng cuối):** Tối ưu hóa kết quả, viết quyển Báo cáo tổng kết + Bài báo khoa học và chuẩn bị bảo vệ trước Hội đồng.
  5. **Yêu cầu bắt buộc về Kiến thức nền tảng để Bảo vệ đạt Giải cao:**
     - Hội đồng chấm NCKH sẽ hỏi các câu hỏi kiểm tra **bản chất cơ bản** (Model thực chất là gì? Tập tham số `state_dict` lưu cái gì? CNN/U-Net trích xuất đặc trưng *feature* ra sao? Nén mô hình làm mất cái gì?). Cả 3 thành viên phải nắm thật chắc lý thuyết nền tảng trước khi phụ thuộc vào code AI.

#### 2. Những gì ĐANG TRIỂN KHAI (In Progress 🔄)
- Hệ thống hóa tài liệu **"Từ điển Bản chất Cốt lõi"** (Model, `state_dict`, Feature, Nén mô hình, Data Bias, Federated Learning) cho tất cả thành viên trong nhóm cùng nắm vững.
- Chờ nhận thêm các bài báo khoa học mẫu về ảnh não/mắt từ thầy hướng dẫn (và thầy Dũng) để đối chiếu chuẩn trình bày.

#### 3. Những gì CHƯA LÀM ĐƯỢC / KẾ HOẠCH TIẾP THEO (Pending / Backlog ⏳)
- [ ] **Giai đoạn 2 (Huấn luyện Phân loại 2D trên 3.564 ảnh thật):** Chạy thực nghiệm đối sánh mô hình nặng vs. mô hình nhẹ và ghi nhận sự thay đổi độ chính xác trước/sau khi nén.
- [ ] **Giai đoạn 3 & 4 (Huấn luyện Khoanh vùng U-Net 2D & Tìm "Điểm vàng" nén mô hình):** Đo đạc đường cong đánh đổi (*Trade-off Curve*) giữa **Tỷ lệ nén tham số (`state_dict`)** và **Độ chính xác (`Accuracy` / `Dice Score`)**.
- [ ] **Giai đoạn 5B (Tùy chọn mở rộng nếu kịp tiến độ):** Mô phỏng kịch bản **Federated Learning (`FedAvg` / `Hierarchical FL`)** chia 3.564 ảnh thành 3 "Bệnh viện giả lập (Edge Workers)" cùng huấn luyện và gửi `state_dict` về `Aggregator`.
- [ ] **Giai đoạn 6:** Hoàn thiện ứng dụng nguyên mẫu và viết quyển Báo cáo NCKH (hoàn thành trước đầu tháng 03/2027).

---

### 🔹 PHIÊN 5 (Ngày 28/12/2026): Tích Hợp Pipeline Tiền Xử Lý Y Khoa Đồng Nhất (Percentile Clip + Brain Crop), Phát Hiện Thực Nghiệm Data Bias & Xây Dựng App Desktop Offline (`.exe`)

#### 1. Những gì ĐÃ LÀM ĐƯỢC (Completed ✅)
- **Kiểm định và đối chiếu 2 gói tài liệu mới (`brainTumorDataPublic.rar` & `NaoU_App.rar`):**
  - Xác nhận bằng mã băm SHA-256 rằng 3.064 file `.mat` trong `brainTumorDataPublic.rar` trùng khớp 100% với bộ Figshare đã tải tại `data/raw/figshare/mat_files/` → đã dọn file `.rar` thừa (`880.5 MB`) khỏi thư mục gốc và bổ sung quy tắc `*.rar`, `dist/`, `build/`, `*.spec` vào [.gitignore](file:///d:/ComputerVision/.gitignore).
  - Thực nghiệm đánh giá chéo mô hình tham khảo `mobilenetv2_brain.onnx` cho thấy bằng chứng thực nghiệm rõ ràng về **Domain Shift & Shortcut Learning** (đúng định hướng phân tích Data Bias của GVHD ở Phiên 4): đạt **99.53%** trên `.mat` gốc (Figshare), nhưng tụt còn **37.03%** khi ảnh chuyển bằng `NORM_MINMAX` không cắt ngoại lai và **45.69%** trên ảnh `.jpg` đa nguồn (Sartaj `Testing`: lớp `no_tumor` đúng 105/105 nhưng 185/289 ca u `.jpg` bị kéo nhầm sang `no_tumor`).
- **Tách và nâng cấp pipeline tiền xử lý MRI 2D chuẩn y khoa ([src/mri_io.py](file:///d:/ComputerVision/src/mri_io.py), [src/dataset.py](file:///d:/ComputerVision/src/dataset.py), [scripts/prepare_data.py](file:///d:/ComputerVision/scripts/prepare_data.py)):**
  - Tách module thuần NumPy/OpenCV [src/mri_io.py](file:///d:/ComputerVision/src/mri_io.py) (không phụ thuộc PyTorch) dùng chung cho huấn luyện, Web App và Desktop App `.exe`.
  - Áp dụng đồng nhất chuỗi chuẩn hóa cho cả 2 nguồn Figshare `.mat` (3.064 cặp ảnh + Mask) và Sartaj `no_tumor` (500 ảnh): `clip_normalize(1%, 99.5%)` → `medianBlur(3)` → tách khung bao hộp sọ Otsu (`find_brain_bbox_2d`) → `crop_pad_square_2d` (256×256 giữ nguyên tỉ lệ hình học cho cả ảnh lẫn Mask) → `CLAHE 2D` → chuẩn hóa `ImageNet MEAN/STD` ([src/config.py](file:///d:/ComputerVision/src/config.py)).
  - Bổ sung tăng cường biến thiên sáng/tương phản nhẹ trên vùng não trong `Dataset` để giảm thiên lệch giữa nguồn `.mat` và `.jpg`; hỗ trợ đọc đường dẫn tiếng Việt Unicode (`np.fromfile` + `cv2.imdecode`) và đọc trực tiếp file `.mat`.
  - Chạy tái chuẩn hóa toàn bộ **3.564 ảnh & Mask 2D thật** (`Train: 2.574`, `Val: 485`, `Test: 505`, chia chặt theo `PID`), kiểm thử toàn vẹn cho thấy **0/430 mask khối u bị mất** sau khi crop hộp sọ.
- **Nâng cấp hệ thống Nguyên mẫu & xây dựng App Desktop Offline đóng gói `.exe`:**
  - Nâng cấp [app/main_app.py](file:///d:/ComputerVision/app/main_app.py) (Streamlit) hỗ trợ tải trực tiếp hồ sơ `.mat` Figshare (tự hiển thị nhãn bác sĩ, `PID` và viền Ground-Truth so sánh với U-Net + Grad-CAM).
  - Xây dựng [app/desktop_app.py](file:///d:/ComputerVision/app/desktop_app.py) (Tkinter + kéo-thả tùy chọn `tkinterdnd2` + ONNX Runtime CPU 100% offline, **không phụ thuộc PyTorch**), tự động nhận diện cả 2 chế độ: **Multi-Task U-Net ONNX** (~37 ms/ảnh, vừa phân loại vừa khoanh vùng + đo diện tích u) và **Classifier ONNX** (~7.4 ms/ảnh).
  - Bổ sung [scripts/run_desktop_app.bat](file:///d:/ComputerVision/scripts/run_desktop_app.bat), [scripts/build_desktop_exe.bat](file:///d:/ComputerVision/scripts/build_desktop_exe.bat) (PyInstaller loại trừ `torch/streamlit`), và cập nhật [scripts/export_and_benchmark_onnx.py](file:///d:/ComputerVision/scripts/export_and_benchmark_onnx.py) tự động nạp checkpoint `best_*.pth` đã huấn luyện khi xuất ONNX.
- **Xây dựng Hệ thống Thiết bị Biên 2 Chế Độ (Dual-Mode Edge AI — `edge/`) phục vụ minh họa cả 2 hướng triển khai trên cùng 1 smartphone ARM64 (`Redmi Note 8`, Snapdragon 665, 4 GB RAM):**
  - [edge/edge_app.py](file:///d:/ComputerVision/edge/edge_app.py): Server HTTP/REST thuần Python + ONNX Runtime (**0% PyTorch**) cho phép chuyển đổi trực tiếp giữa **Chế độ 1 (Smartphone On-Device Offline, full CPU)** và **Chế độ 2 (Giả lập Vi máy tính nhúng SBC / LAN Server có khóa luồng CPU 1/2/4 threads, Telemetry RAM/Nhiệt độ SoC & Inference Log thời gian thực)**, kèm sẵn bảng phân tích ưu/nhược điểm & định hướng khắc phục từng hướng ngay trên giao diện thuyết trình.
  - [edge/edge_benchmark.py](file:///d:/ComputerVision/edge/edge_benchmark.py): Tự động đo Latency trung bình, P95, FPS, RAM RSS và nhiệt độ SoC theo từng mốc luồng CPU (`1T / 2T / 4T / Auto`) và xuất CSV cho bài báo.
  - [edge/setup_termux_edge.sh](file:///d:/ComputerVision/edge/setup_termux_edge.sh) & [scripts/deploy_to_android.ps1](file:///d:/ComputerVision/scripts/deploy_to_android.ps1): Đóng gói & đẩy 1 lệnh qua ADB sang `/sdcard/BrainTumorEdge/` (kèm model `.onnx` + 4 ảnh MRI mẫu đủ 4 lớp `.mat`/`.png`).

#### 2. Những gì ĐANG TRIỂN KHAI (In Progress 🔄)
- Sẵn sàng bước vào huấn luyện chính thức Giai đoạn 2 (`scripts/train_cls.py`) và Giai đoạn 3–4 (`scripts/train_seg.py`) trên bộ 3.564 ảnh & Mask vừa tái chuẩn hóa bằng GPU **NVIDIA Quadro T1000**.

#### 3. Những gì CHƯA LÀM ĐƯỢC / KẾ HOẠCH TIẾP THEO (Pending / Backlog ⏳)
- [ ] **Giai đoạn 2 (Huấn luyện Phân loại 2D trên dữ liệu thật đã chuẩn hóa mới):** Chạy `basic_cnn`, `mobilenet_v2`, `resnet18` trên 3.564 ảnh thật, xuất Accuracy/Macro-F1/Confusion Matrix và đánh giá chéo domain trên Sartaj `Testing`.
- [ ] **Giai đoạn 3 & 4 (Huấn luyện U-Net & Multi-Task U-Net 2D + Tìm "Điểm vàng" nén mô hình):** Chạy `standard_unet` và `light_multitask_unet`, xuất trọng số ONNX FP32/INT8 thật và vẽ đường cong đánh đổi Dung lượng nén vs. Accuracy/Dice Score.
- [ ] **Giai đoạn 5B (Mở rộng nếu kịp tiến độ):** Mô phỏng `Federated Learning (FedAvg)` trên 3 bệnh viện giả lập.
- [ ] **Giai đoạn 6:** Đóng gói bản `.exe` chính thức bằng `scripts/build_desktop_exe.bat` với trọng số đã huấn luyện thật và hoàn thiện Báo cáo tổng kết + Bài báo NCKH.

---

## 📊 III. BẢNG TỔNG HỢP TRẠNG THÁI CÁC HẠNG MỤC (MILESTONE TRACKER)

| Giai đoạn | Hạng mục công việc | Trạng thái | Ghi chú / Kết quả |
| :--- | :--- | :---: | :--- |
| **GĐ 0** | Chốt đề tài, họp GVHD định hướng 4 tháng & Khởi tạo Git/Codebase | ✅ **Hoàn thành** | Đã họp GVHD (03/11): Chốt 3.564 ảnh 2D, Nén mô hình + Mở rộng FL |
| **GĐ 1A** | Cài đặt `.venv` (Python 3.11 + CUDA GPU) & Kiểm thử luồng dữ liệu 2D | ✅ **Hoàn thành** | Đã nhận GPU Quadro T1000 & chạy thông suốt toàn bộ code |
| **GĐ 1B** | Tải & Chuẩn hóa MRI 2D bệnh nhân thật (Percentile Clip + Brain Crop + Mask) | ✅ **Hoàn thành** | **3.564 ảnh & Mask 2D thật** (`Train: 2574`, `Val: 485`, `Test: 505`, `0/430` mask lỗi) |
| **GĐ 2** | Nắm vững lý thuyết căn bản + Huấn luyện Phân loại CNN 2D trên dữ liệu thật | 🔄 **Đang triển khai** | Pipeline `ImageNet Norm` + chống Data Bias đã sẵn sàng để train thật |
| **GĐ 3** | Huấn luyện Khoanh vùng U-Net 2D & Tìm "Điểm vàng" nén mô hình | ⏳ **Chưa làm** | Sẵn sàng chạy `train_seg.py` trên dữ liệu vừa chuẩn hóa |
| **GĐ 4** | Tích hợp Đa nhiệm + Đo diện tích u + Bản đồ nhiệt Grad-CAM | ✅ **Khung code xong** | Đã đồng bộ `mri_io.py`, `gradcam.py`, `metrics.py`; chờ trọng số thật |
| **GĐ 5** | Xuất chuẩn ONNX (tự nạp checkpoint), nén INT8 & Mở rộng Federated Learning | 🔄 **Đã xong bước 1** | `export_and_benchmark_onnx.py` đã tự nạp `best_*.pth`; chờ chạy lại sau train |
| **GĐ 6** | Ứng dụng Nguyên mẫu (Web + Desktop `.exe` + Edge 2 chế độ) & Viết Báo cáo | 🔄 **Đang triển khai** | Đã xong Web (`main_app.py`), Desktop `.exe` (`desktop_app.py`) & Edge 2 chế độ (`edge/`) |
