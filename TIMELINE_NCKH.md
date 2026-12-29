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

### 🔹 PHIÊN 6 (Ngày 28/12/2026): Triển Khai Thực Tế & Đo Benchmark Phần Cứng Biên ARM64 Thật Trên Smartphone (`Xiaomi Redmi Note 8` — Snapdragon 665, 4 GB RAM)

#### 1. Những gì ĐÃ LÀM ĐƯỢC (Completed ✅)
- **Triển khai thành công Dual-Mode Edge AI chạy Native ARM64 trên `Xiaomi Redmi Note 8` (Snapdragon 665 `SM6125`, `aarch64`, 4 GB RAM, 0% PyTorch):**
  - Xử lý triệt để 3 lỗi thực chiến khi đưa AI lên thiết bị biên Android/Termux:
    1. Bỏ lớp giả lập `proot-distro` (gặp spinlock seccomp trên Android 17) → chuyển thẳng sang **Native Termux ARM64** (`onnxruntime 1.32.0`, `opencv 5.1.0`, `numpy`, `pillow`, `h5py` + nâng cấp `libc++`, `dbus`) giúp chạy sát phần cứng NEON ARM64 không overhead.
    2. Viết cơ chế fallback thuần Python `zlib` đọc trực tiếp chunk HDF5 (`_read_h5_dataset_safe` trong [src/mri_io.py](file:///d:/ComputerVision/src/mri_io.py)) để giải nén ảnh `.mat` Figshare ngay cả khi `libhdf5` của thiết bị biên không cài sẵn plugin deflate.
    3. Xác thực sống cả **2 Chế độ chuyển đổi** qua API LAN (`http://172.20.8.120:8000`) & USB forward (`127.0.0.1:8000`): đọc & vẽ viền thành công cả 3 hồ sơ `.mat` (`1.mat`, `709.mat`, `2135.mat`) lẫn `.png` ở các cấu hình `Smartphone Auto`, `SBC 2T`, `SBC 1T`.
- **Thu thập Bảng Số Liệu Thực Nghiệm Phần Cứng Biên ARM64 Thật ([outputs/tables/edge_arm64_benchmark_redmi_note8.csv](file:///d:/ComputerVision/outputs/tables/edge_arm64_benchmark_redmi_note8.csv)):**

| Mô hình 2D (`256×256`) | Dung lượng | 1T (Ultra-Low SBC) | 2T (≈ Orange Pi H618) | 4T (≈ Raspberry Pi 4) | Auto (8T Smartphone) | RAM RSS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Standard 2D U-Net (Baseline Nặng)** | 118.37 MB | **11.514 ms** (0.1 FPS) | **5.881 ms** (0.2 FPS) | **3.175 ms** (0.3 FPS) | **3.176 ms** (0.3 FPS) | 409 MB |
| **Lightweight Multi-Task 2D U-Net (Đề xuất · FP32)** | **3.76 MB** | **781 ms** (1.3 FPS) | **405 ms** (2.5 FPS) | **242 ms** (4.1 FPS) | **243 ms** (4.1 FPS) | **264 MB** |
| **Lightweight Multi-Task 2D U-Net (Dynamic INT8)** | **1.03 MB** | 982 ms (1.0 FPS) | 630 ms (1.6 FPS) | 490 ms (2.0 FPS) | 489 ms (2.0 FPS) | **245 MB** |
| **MobileNetV2 2D Classifier (FP32)** | 8.43 MB | 127 ms (7.9 FPS) | 67 ms (14.9 FPS) | **41 ms** (24.3 FPS) | **41 ms** (24.4 FPS) | 162 MB |
| **Basic 4-Layer 2D CNN (FP32)** | 1.49 MB | 216 ms (4.6 FPS) | 111 ms (9.0 FPS) | 62 ms (16.0 FPS) | 62 ms (16.0 FPS) | 157 MB |

  - **Nhận xét khoa học đắt giá rút ra từ đo đạc phần cứng thật:**
    1. Trên thiết bị biên ARM64, mô hình đề xuất **Lightweight Multi-Task 2D U-Net (`3.76 MB`) nhanh hơn `Standard 2D U-Net (118 MB)` từ 13.1× đến 14.7×** (`242 ms` vs `3.175 ms` ở 4T; `781 ms` vs `11.514 ms` ở 1T), tiết kiệm **~35% RAM** (`264 MB` vs `409 MB`), nhiệt độ SoC giữ nguyên ổn định ở `37.0°C` — đồng thời thực hiện luôn **cả 2 tác vụ Phân loại + Khoanh vùng**.
    2. Cũng xác nhận thực nghiệm trên ARM64 rằng **Dynamic INT8** giảm dung lượng file từ `3.76 MB` xuống `1.03 MB` (`-72.6%`) và giảm RAM thêm `~20 MB`, nhưng bị chậm hơn `FP32` (~2×) do overhead ép kiểu động → tạo động lực rõ ràng cho thực nghiệm **Static INT8 (QDQ) & FP16** ở bước tìm "Điểm vàng" Giai đoạn 5.

#### 2. Những gì ĐANG TRIỂN KHAI (In Progress 🔄)
- Dual-Mode Edge Server đã sẵn sàng chạy sống trên `Redmi Note 8` (`http://172.20.8.120:8000`); chờ thay thế bộ trọng số đã huấn luyện chính thức từ GPU Quadro T1000.

#### 3. Những gì CHƯA LÀM ĐƯỢC / KẾ HOẠCH TIẾP THEO (Pending / Backlog ⏳)
- [ ] **Vá `DiceLoss2D` (tách `Tumor-only Dice` vs `No-Tumor FP Rate`) + thêm `JPEG Compression Augmentation`** chống Data Bias trước khi train chính thức.
- [ ] **Giai đoạn 2, 3, 4:** Huấn luyện chính thức trên GPU Quadro T1000 (`BasicCNN`, `MobileNetV2`, `ResNet18`, `StandardUNet`, `LightweightMultiTaskUNet`) và chấm chéo trên `Sartaj Testing` (394 ảnh JPG).
- [ ] **Giai đoạn 5:** Dựng đường cong **"Điểm vàng" (Pareto Curve)** (`base_filters` + `FP32 / FP16 / Static-INT8 QDQ`) + mô phỏng `Federated Learning (FedAvg)` rồi đẩy lại file `.onnx` thật sang `Redmi Note 8`.
- [ ] **Giai đoạn 6:** Đóng gói `.exe` + hoàn thiện Báo cáo tổng kết và Bài báo NCKH cấp trường.

---

### 🔹 PHIÊN 7 (Ngày 28/12/2026): Hoàn Tất Giai Đoạn 2 — Huấn Luyện Đối Sánh 4 Mô Hình Phân Loại CNN 2D Trên GPU Quadro T1000 & Kiểm Định Chéo Chống Data Bias

#### 1. Những gì ĐÃ LÀM ĐƯỢC (Completed ✅)
- **Triển khai 3 nâng cấp thuật toán trước khi huấn luyện chính thức:**
  1. Vá hàm mất mát [src/utils/losses.py](file:///d:/ComputerVision/src/utils/losses.py) (`DiceLoss2D` tự bỏ qua mask rỗng `no_tumor` để không gây phạt giả `1.0`/triệt tiêu gradient, để `BCEWithLogitsLoss` giám sát nền 0) và tách chỉ số [src/utils/metrics.py](file:///d:/ComputerVision/src/utils/metrics.py) thành **`Tumor-only Dice/IoU`** + **`No-Tumor FP Pixel Rate`**.
  2. Bổ sung **Random JPEG Compression Augmentation (`quality 70–95`, `p=0.5`)** + **RAM-cache dataset** trong [src/dataset.py](file:///d:/ComputerVision/src/dataset.py) và `Weighted CrossEntropyLoss (label_smoothing=0.05)` trong [scripts/train_cls.py](file:///d:/ComputerVision/scripts/train_cls.py).
  3. Xác định & xử lý lỗi tràn số `FP16 AMP` trên kiến trúc Turing `TU117` (NVIDIA Quadro T1000 không có Tensor Cores làm `MobileNetV2` bị `NaN` ở FP16) → chuyển mặc định sang **`FP32` thuần + `grad_clip(1.0)`** chạy ổn định tuyệt đối.
- **Bảng Kết Quả Thực Nghiệm Huấn Luyện Phân Loại 4 Lớp Trên 3.564 Ảnh Thật ([outputs/tables/cls_results.csv](file:///d:/ComputerVision/outputs/tables/cls_results.csv)):**

| Mô hình 2D (`256×256`) | Tham số | Checkpoint | Val Acc | **Test PID Acc (505 ảnh)** | **Test Macro-F1** | **Cross-Domain Sartaj JPG (394 ảnh)** | **Cross Macro-F1** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BasicCNN2D` (4 lớp tự xây)** | 0.390 M | 1.50 MB | 93.40% | **87.33%** | 87.37% | 40.86% | 35.43% |
| **`MobileNetV2` (Nhẹ đề xuất)** | **2.229 M** | **8.74 MB** | 98.76% | **93.86%** | **93.28%** | **54.31%** (+8.62% vs `NaoU_App`) | **53.70%** |
| **`ResNet18` (Trung bình)** | 11.179 M | 42.72 MB | 99.18% | **94.26%** | **93.79%** | **57.61%** (+11.92% vs `NaoU_App`) | **57.49%** |
| **`ResNet50` (Baseline Nặng)** | 23.516 M | 90.01 MB | 99.18% | **95.05%** | **94.36%** | **58.63%** (+12.94% vs `NaoU_App`) | **58.91%** |

  - **Đầu ra hình ảnh đã lưu tự động tại `outputs/figures/`:** 4 biểu đồ hội tụ (`curve_cls_*.png`) và 4 Ma trận nhầm lẫn (`cm_cls_*.png`) cho cả 4 mô hình.
  - **2 phát hiện khoa học trọng tâm đưa vào Báo cáo NCKH:**
    1. *Hiệu quả đánh đổi (Trade-off):* `MobileNetV2` (`2.23M`, `8.74 MB`) đạt **`93.86%`** trên tập Test chia chặt theo `PID` (vượt mục tiêu `>90%`), chỉ thua `ResNet50` (`95.05%`) đúng **`1.19%`** nhưng **nhẹ hơn 10.5 lần số tham số** và chạy **`41 ms` (`24.4 FPS`)** trên `Redmi Note 8`.
    2. *Bằng chứng thực nghiệm Data Bias:* Chuẩn hóa đồng nhất + JPEG Augmentation giúp kéo độ chính xác ngoại miền trên `Sartaj JPG` từ `45.69%` (`NaoU_App`) lên `54.31%` (`MobileNetV2`) và `58.63%` (`ResNet50`). Tuy nhiên khoảng chênh còn lại giữa nội miền (`93.86%`) và ngoại miền (`54.31%`) chứng minh hiện tượng *Single-source Class Confounding* (khi 100% lớp `no_tumor` đến từ 1 nguồn `.jpg` khác với nguồn `.mat` của 3 lớp u) → tạo cơ sở khoa học thuyết phục cho định hướng học liên kết đa bệnh viện **Federated Learning (`FedAvg`)**.

#### 2. Những gì ĐANG TRIỂN KHAI (In Progress 🔄)
- Sẵn sàng chuyển sang **Bước 2 (GĐ 3 & 4):** Huấn luyện đối sánh `StandardUNet2D` vs `LightweightMultiTaskUNet2D` (`base_filters=32`) trên 3.564 cặp ảnh & Mask thật bằng GPU Quadro T1000.

#### 3. Những gì CHƯA LÀM ĐƯỢC / KẾ HOẠCH TIẾP THEO (Pending / Backlog ⏳)
- [ ] **Bước 2 (GĐ 3 & 4):** Chạy `scripts/train_seg.py` cho `light_multitask_unet` (`base_filters=32`) và `standard_unet`, đo `Tumor-only Dice > 80%`, `No-Tumor FP Rate` & `Grad-CAM Energy-in-Mask`.
- [ ] **Bước 3 (GĐ 5 — Điểm vàng nén `state_dict`):** Quét `base_filters ∈ {8, 16, 24, 32}` + xuất `ONNX FP32 / FP16 / Static-INT8 (QDQ)` vẽ đường cong Pareto và đẩy trọng số thật sang **`Redmi Note 8`**.
- [ ] **Bước 4 (GĐ 5B — Mở rộng):** Chạy mô phỏng `Federated Learning (FedAvg)` 3 bệnh viện theo `PID`.
- [ ] **Giai đoạn 6:** Đóng gói `.exe` với trọng số thật & hoàn thiện Báo cáo tổng kết + Bài báo NCKH.

---

### 🔹 PHIÊN 8 (Ngày 28–29/12/2026): Hợp Nhất Đầu Mục 2 (`dau-muc-2`) & Đồng Bộ 7 Trọng Số Khoanh Vùng/Đa Nhiệm Vào `main`

#### 1. Những gì ĐÃ LÀM ĐƯỢC (Completed ✅)
- **Kéo & kiểm định toàn vẹn 7 file trọng số từ Google Drive (`mo-hinh-dau-muc-2`) vào `outputs/checkpoints/`** (thay thế bản demo `24/10` chỉ có `30 batches`):
  - **5 checkpoint PyTorch (`.pth`) đã train thật:** `best_seg_light_multitask_unet.pth` (`4.09 MB`, `batches_tracked=2280`), `best_seg_light_unet.pth` (`3.82 MB`), `best_seg_light_unet_noclahe.pth` (`3.82 MB`), `best_seg_mobilenetv2_unet.pth` (`8.44 MB`), `best_seg_mobilenetv2_unet_strongaug.pth` (`8.44 MB`, `batches_tracked=3040`).
  - **2 mô hình ONNX FP32 Đa nhiệm (`.onnx`):** `light_multitask_unet_2d_fp32.onnx` (`4.13 MB`) và `mobilenetv2_unet_2d_fp32.onnx` (`8.43 MB`, cùng chuẩn I/O `input (N,3,256,256) → seg_logits (N,1,256,256), cls_logits (N,4)`).
- **Hợp nhất nhánh `origin/dau-muc-2` vào `main` và đấu nối đồng bộ toàn bộ 3 nền tảng triển khai:**
  - Hợp nhất kiến trúc `MobileNetV2MultiTaskUNet2D` ([src/models/unet_2d.py](file:///d:/ComputerVision/src/models/unet_2d.py)), kịch bản đánh giá/phân tích ([scripts/eval_seg.py](file:///d:/ComputerVision/scripts/eval_seg.py), [scripts/analyze_data.py](file:///d:/ComputerVision/scripts/analyze_data.py)), `manifest.csv` lọc trùng ([data/splits/manifest.csv](file:///d:/ComputerVision/data/splits/manifest.csv)), toàn bộ bảng CSV `table2_*.csv` & hình `contours_*.png`.
  - Bổ sung ưu tiên nạp `mobilenetv2_unet_2d_fp32.onnx` song song `light_multitask_unet_2d_fp32.onnx` vào [app/main_app.py](file:///d:/ComputerVision/app/main_app.py), [app/desktop_app.py](file:///d:/ComputerVision/app/desktop_app.py), [edge/edge_app.py](file:///d:/ComputerVision/edge/edge_app.py), [scripts/deploy_to_android.ps1](file:///d:/ComputerVision/scripts/deploy_to_android.ps1) và [scripts/build_desktop_exe.bat](file:///d:/ComputerVision/scripts/build_desktop_exe.bat).
- **Dữ liệu & Phát hiện ảnh trùng:** tạo lại bằng `prepare_data.py` của nhóm (`2574/485/505`, 0 bệnh nhân trùng tập, 0 mask u rỗng). Phát hiện 500 ảnh `no_tumor` chỉ có **297 ảnh khác nhau** (`41/75` ở Test và `45/75` ở Val có ảnh trùng trong Train) → đã đánh dấu trong `data/splits/manifest.csv` và lọc khi huấn luyện/đánh giá khoanh vùng.
- **Kết quả Test Khoanh vùng & Đa nhiệm (430 ảnh có u, 50 ảnh không u đã lọc trùng, seed 42, train CPU)** ([outputs/tables/table2_segmentation.csv](file:///d:/ComputerVision/outputs/tables/table2_segmentation.csv)):

| Cấu hình | Tham số | Epoch | Dice | KTC 95% | IoU | HD95 trung vị | Pixel báo nhầm | Accuracy phân loại |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| A. U-Net nhẹ, không CLAHE | 0.92 M | 15 | 72.00% | 65.7-78.0 | 62.22% | 11.4 px | 0.58% | - |
| B. U-Net nhẹ, CLAHE | 0.92 M | 15 | 73.17% | 67.6-78.4 | 63.36% | 10.7 px | 0.76% | - |
| C. `light_multitask_unet` | 0.99 M | 15 | 69.60% | 63.0-76.0 | 59.76% | 11.4 px | 0.31% | 87.92% |
| D. `standard_unet` | 31.04 M | 15 | 72.38% | 66.0-78.5 | 62.44% | 11.1 px | 0.72% | - |
| E. Encoder MobileNetV2 | 2.04 M | 15 | 77.67% | 72.3-82.7 | 68.46% | 6.0 px | 0.05% | 93.12% |
| **F. Như E, tăng cường mạnh** | **2.04 M** | **30** | **78.47%** | **73.4-83.4** | **69.33%** | **5.7 px** | **0.12%** | **95.62%** |

- **So sánh từng cặp (chênh lệch Dice, KTC 95% lấy mẫu lại theo bệnh nhân):**
  - CLAHE (B - A): `+1.2` điểm (`-0.4` đến `+3.0`), chưa đủ bằng chứng là có tác dụng.
  - Đa nhiệm (C - B): `-3.6` điểm (`-5.8` đến `-1.6`), thêm nhánh phân loại làm giảm Dice ở bản nhẹ.
  - U-Net chuẩn so với bản nhẹ (D - B): `-0.8` điểm (`-2.9` đến `+1.3`), bản nhẹ không thua dù ít tham số hơn ~34 lần.
  - Encoder huấn luyện sẵn (E - C): **`+8.1` điểm** (`+4.4` đến `+12.2`), cải thiện rõ nhất.
  - F - E: `+0.8` điểm (`-0.6` đến `+2.4`), tăng ổn định phân loại lên `95.62%`.
- **Theo loại u (F):** `meningioma 90.1%`, `pituitary 88.5%`, `glioma 67.0%` (viền mờ kéo Dice chung xuống dưới 80%).
- **Ghép 2 nhánh phân loại + khoanh vùng** (xóa mask nếu báo `no_tumor`): báo động giả giảm từ `12/50` xuống **`0/50`**, Dice không đổi (F).

#### 2. Những gì ĐANG TRIỂN KHAI (In Progress 🔄)
- Dice chung đạt `78.47%` (còn thiếu `1.53%` so với mục tiêu `80%`), sẵn sàng đẩy lên GPU Quadro T1000 chạy thêm epoch & 2–3 seed.

#### 3. Những gì CHƯA LÀM ĐƯỢC / KẾ HOẠCH TIẾP THEO (Pending / Backlog ⏳)
- [ ] Fine-tune / chạy lại cấu hình F trên GPU **Quadro T1000** (2–3 seed, 45–60 epoch) để vượt mốc `Dice > 80%`.
- [ ] Tính lại Accuracy của 4 mô hình phân loại (Phiên 7) trên Test đã lọc ảnh trùng theo `manifest.csv`.
- [ ] `Grad-CAM Energy-in-Mask` ở tầng đáy `8×8` chỉ đạt `3.3%` (F) / `4.1%` (C) ≈ diện tích u trung bình (`2.27%`) → dùng trực tiếp **Mask xác suất U-Net + Contour** làm giải thích XAI chính.
- [ ] Chạy lại `export_and_benchmark_onnx.py` (cập nhật lại các file `_int8.onnx` & `_cls_*.onnx` từ trọng số thật) và đo bổ sung `mobilenetv2_unet_2d_fp32.onnx` trên **`Redmi Note 8`**.

---

## 📊 III. BẢNG TỔNG HỢP TRẠNG THÁI CÁC HẠNG MỤC (MILESTONE TRACKER)

| Giai đoạn | Hạng mục công việc | Trạng thái | Ghi chú / Kết quả |
| :--- | :--- | :---: | :--- |
| **GĐ 0** | Chốt đề tài, họp GVHD định hướng 4 tháng & Khởi tạo Git/Codebase | ✅ **Hoàn thành** | Đã họp GVHD (03/11): Chốt 3.564 ảnh 2D, Nén mô hình + Mở rộng FL |
| **GĐ 1A** | Cài đặt `.venv` (Python 3.11 + CUDA GPU) & Kiểm thử luồng dữ liệu 2D | ✅ **Hoàn thành** | Đã nhận GPU Quadro T1000 & chạy thông suốt toàn bộ code |
| **GĐ 1B** | Tải & Chuẩn hóa MRI 2D bệnh nhân thật (Percentile Clip + Brain Crop + Mask) | ✅ **Hoàn thành** | **3.564 ảnh & Mask 2D thật** (`Train: 2574`, `Val: 485`, `Test: 505`, `0/430` mask lỗi, có `manifest.csv` lọc trùng) |
| **GĐ 2** | Nắm vững lý thuyết căn bản + Huấn luyện Phân loại CNN 2D trên dữ liệu thật | ✅ **Hoàn thành** | Đã train 4 model trên T1000: `MobileNetV2 93.86%`, `ResNet18 94.26%`, `ResNet50 95.05%` |
| **GĐ 3** | Huấn luyện Khoanh vùng U-Net 2D & Tìm "Điểm vàng" nén mô hình | 🔄 **Đang triển khai** | Đã hợp nhất 6 cấu hình A–F + 7 file trọng số thật (F: Dice `78.47%`, Acc `95.62%`); chờ chạy GPU >80% & quét `base_filters` |
| **GĐ 4** | Tích hợp Đa nhiệm + Đo diện tích u + Bản đồ nhiệt Grad-CAM | 🔄 **Đang triển khai** | Đa nhiệm & đo diện tích u đã chạy với trọng số thật trên Web/Desktop/Edge; Grad-CAM đáy `8×8` cần phân tích rõ hạn chế |
| **GĐ 5** | Xuất chuẩn ONNX (tự nạp checkpoint), nén INT8 & Mở rộng Federated Learning | 🔄 **Đã xong bước 1** | `export_and_benchmark_onnx.py` đã tự nạp `best_*.pth`; chờ chạy lại sau train |
| **GĐ 6** | Ứng dụng Nguyên mẫu (Web + Desktop `.exe` + Edge ARM64 2 chế độ) & Báo cáo | 🔄 **Đang triển khai** | Đã chạy & đo thực tế thành công trên `Redmi Note 8` (`242 ms` vs `3.175 ms` Baseline) |

---

## 🧾 IV. TỔNG HỢP KẾT QUẢ, KẾT LUẬN & Ý NGHĨA KHOA HỌC (CẬP NHẬT ĐẾN 28/12/2026 — TRÍCH XUẤT VIẾT BÁO CÁO NCKH)

### 1. VÌ CÁI GÌ? (Bối cảnh bài toán & Lý do kỹ thuật)
- **Nỗi đau thực tế trong y tế tuyến cơ sở:** Các mô hình học sâu chẩn đoán u não phổ biến hiện nay thường dùng ảnh 3D hoặc kiến trúc 2D rất nặng (ví dụ `Standard 2D U-Net` nặng `118.4 MB`, `31.04M` tham số; `ResNet50` nặng `90 MB`), đòi hỏi máy chủ GPU đắt tiền hoặc phải đẩy ảnh bệnh nhân lên Cloud — gây **tốn kém chi phí, phụ thuộc Internet và vi phạm quyền riêng tư hồ sơ y tế**.
- **Lỗ hổng phương pháp luận ở các nghiên cứu sinh viên thông thường:** Nhiều hệ thống chỉ báo cáo độ chính xác rất cao (`98–99%`) nhưng dính **Data Leakage** (lát cắt của cùng 1 bệnh nhân rơi vào cả Train và Test), dính **Data Bias / Shortcut Learning** (mạng học mẹo định dạng `.mat` vs `.jpg` nên ra ảnh nguồn khác bị đoán sai hàng loạt), hoặc chỉ phân loại mà không khoanh vùng khối u và không giải thích được AI nhìn vào đâu (*hộp đen*).
- **Vì sao nhóm chọn lộ trình hiện tại:** Chuẩn hóa **100% ảnh MRI 2D (`256×256`)**, chia tập chặt theo **Mã bệnh nhân (`PID`)**, kết hợp **tiền xử lý y khoa đồng nhất**, xây dựng kiến trúc **Đa nhiệm siêu nhẹ (`Depthwise Separable Conv`)** xuất chuẩn **ONNX** để chạy **100% offline trên thiết bị biên (CPU yếu / Smartphone / Vi máy tính SBC)**.

---

### 2. MONG MUỐN GÌ? (Mục tiêu & 3 Câu hỏi Nghiên cứu cốt lõi)
Nhóm hướng tới xây dựng trọn vẹn chuỗi **Nghiên cứu → Tối ưu hóa → Triển khai thực địa (End-to-End Edge AI)** trả lời 3 câu hỏi khoa học (theo đúng định hướng GVHD):
1. **RQ1 (Độ tin cậy & Chống thiên lệch dữ liệu):** Đạt độ chính xác phân loại 4 lớp **`> 90%`** trên tập đánh giá độc lập chia theo `PID` (không rò rỉ), đồng thời định lượng và giảm thiểu hiện tượng **Data Bias / Domain Shift** giữa các nguồn ảnh MRI khác nhau.
2. **RQ2 (Đa nhiệm gọn nhẹ & Giải thích XAI):** Hợp nhất Phân loại 4 lớp + Khoanh vùng viền khối u (`Tumor-only Dice > 80%`, `No-Tumor FP < 2%`) + Đo diện tích u (`px`, `%`) + Bản đồ nhiệt `Grad-CAM` vào duy nhất 1 mô hình siêu nhẹ (`< 4 MB`).
3. **RQ3 ("Điểm vàng" nén `state_dict` & Thiết bị biên 2 hướng):** Tìm ra điểm cân bằng tối ưu (*Pareto Sweet Spot*) giữa dung lượng `state_dict` / tốc độ CPU-ARM64 và độ chính xác; kiểm chứng sống cả **2 hướng thiết bị biên** (**Smartphone On-Device** & **Vi máy tính nhúng SBC qua LAN**) và hướng mở rộng bảo mật **Federated Learning (`FedAvg`)**.

---

### 3. ĐÃ LÀM NHỮNG GÌ? (Tổng hợp toàn bộ công việc qua 7 phiên · 24/10 → 28/12/2026)
1. **Nền tảng học thuật & Quy trình nhóm (Phiên 1, 4):**
   - Hoàn thiện Cẩm nang Kiến thức Cốt lõi 6 học phần ([CAM_NANG_KIEN_THUC_COT_LOI.md](file:///d:/ComputerVision/docs/CAM_NANG_KIEN_THUC_COT_LOI.md) + PDF), Tổng quan 5 bài báo quốc tế chuẩn trích dẫn ([TONG_QUAN_BAI_BAO_THAM_KHAO.md](file:///d:/ComputerVision/docs/TONG_QUAN_BAI_BAO_THAM_KHAO.md)), Slide phân công 3 đầu mục ([Slide_Phan_Cong_NCKH_MRI_2D.html](file:///d:/ComputerVision/docs/Slide_Phan_Cong_NCKH_MRI_2D.html)) và tài liệu định hướng triển khai Word ([Tong_quan_Huong_trien_khai_NCKH_U_nao.docx](file:///d:/ComputerVision/outputs/Tong_quan_Huong_trien_khai_NCKH_U_nao.docx)).
2. **Dữ liệu y khoa thật & Pipeline tiền xử lý chuẩn hóa đồng nhất (Phiên 3, 5):**
   - Tải và chuẩn hóa **3.564 ảnh & Mask MRI 2D thật** (3.064 hồ sơ `.mat` Figshare của 233 bệnh nhân + 500 ca `no_tumor` Sartaj), chia tập chặt theo **`PID`** (`Train: 2.574` / `Val: 485` / `Test: 505`).
   - Tách module thuần NumPy/OpenCV không phụ thuộc PyTorch ([src/mri_io.py](file:///d:/ComputerVision/src/mri_io.py)) áp dụng đồng bộ cho mọi nguồn: `Percentile Clip [1%, 99.5%]` → `MedianBlur(3)` → `Otsu Brain Crop + Pad Square (256×256)` → `CLAHE 2D` → `ImageNet Mean/Std`, kèm `Random JPEG Compression Augmentation` chống Data Bias và bộ đọc `.mat` fallback `zlib` thuần Python cho thiết bị biên.
3. **Hoàn thiện thuật toán cốt lõi & Huấn luyện Giai đoạn 2 trên GPU Quadro T1000 (Phiên 2, 7):**
   - Vá hàm mất mát [src/utils/losses.py](file:///d:/ComputerVision/src/utils/losses.py) (`DiceLoss2D` tự bỏ qua mask rỗng `no_tumor`) và tách chỉ số [src/utils/metrics.py](file:///d:/ComputerVision/src/utils/metrics.py) thành `Tumor-only Dice/IoU` + `No-Tumor FP Rate`.
   - Khắc phục lỗi tràn số `FP16 AMP` trên GPU Turing `TU117` (Quadro T1000), tối ưu RAM-cache và hoàn tất huấn luyện đối sánh **4 mô hình Phân loại CNN 2D** (`BasicCNN2D`, `MobileNetV2`, `ResNet18`, `ResNet50`), kiểm định kép trên cả **In-domain PID Test (505 ảnh)** lẫn **Cross-domain Sartaj JPG (394 ảnh)**.
4. **Xây dựng & Kiểm chứng sống Hệ sinh thái Triển khai 3 nền tảng + Thiết bị biên ARM64 thật (Phiên 5, 6):**
   - **Web App XAI** ([app/main_app.py](file:///d:/ComputerVision/app/main_app.py)): Streamlit 4 khung trực quan (Gốc → CLAHE → Grad-CAM → Viền U-Net & GT), hỗ trợ nạp trực tiếp `.mat`.
   - **App Desktop Offline Windows (`.exe`)** ([app/desktop_app.py](file:///d:/ComputerVision/app/desktop_app.py), [scripts/build_desktop_exe.bat](file:///d:/ComputerVision/scripts/build_desktop_exe.bat)): Tkinter + ONNX Runtime CPU, 0% PyTorch, đọc `.mat` & vẽ viền khối u.
   - **Hệ thống Thiết bị biên 2 Chế độ (Dual-Mode Edge AI)** ([edge/edge_app.py](file:///d:/ComputerVision/edge/edge_app.py), [edge/edge_benchmark.py](file:///d:/ComputerVision/edge/edge_benchmark.py), [scripts/deploy_to_android.ps1](file:///d:/ComputerVision/scripts/deploy_to_android.ps1)): Đã cài **Native ARM64** (`onnxruntime 1.32.0`, `opencv 5.1.0`, 0% PyTorch) và chạy kiểm thử sống trực tiếp trên **`Xiaomi Redmi Note 8` (Snapdragon 665, 4 GB RAM)** với cả 2 chế độ **Smartphone On-Device** và **SBC LAN Server (khóa luồng `1T/2T/4T`)**.

---

### 4. THU ĐƯỢC CÁI GÌ? (Tổng hợp toàn bộ bằng chứng định lượng đã xác thực)

#### A. Kết quả Huấn luyện Phân loại 4 lớp & Kiểm định Chéo Chống Data Bias ([outputs/tables/cls_results.csv](file:///d:/ComputerVision/outputs/tables/cls_results.csv))
| Mô hình 2D (`256×256`) | Tham số | Checkpoint | Val Acc | **Test PID Acc (505 ảnh)** | **Test Macro-F1** | **Cross-Domain Sartaj JPG (394 ảnh)** | **Cross Macro-F1** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Đối chứng ngoài: `NaoU_App` (ONNX có sẵn)* | *2.23 M* | *8.85 MB* | *-* | *37.03%* *(ép MINMAX)* | *40.98%* | *45.69%* | *-* |
| **`BasicCNN2D` (4 lớp tự xây)** | 0.390 M | 1.50 MB | 93.40% | **87.33%** | 87.37% | 40.86% | 35.43% |
| **`MobileNetV2` (Nhẹ đề xuất)** | **2.229 M** | **8.74 MB** | 98.76% | **93.86%** | **93.28%** | **54.31%** (`+8.62%`) | **53.70%** |
| **`ResNet18` (Trung bình)** | 11.179 M | 42.72 MB | 99.18% | **94.26%** | **93.79%** | **57.61%** (`+11.92%`) | **57.49%** |
| **`ResNet50` (Baseline nặng)** | 23.516 M | 90.01 MB | 99.18% | **95.05%** | **94.36%** | **58.63%** (`+12.94%`) | **58.91%** |

*(Kèm 8 hình biểu đồ hội tụ & Ma trận nhầm lẫn lưu sẵn trong `outputs/figures/`.)*

#### B. Kết quả Benchmark Phần cứng Đa tầng: CPU Laptop x86 vs. Thiết bị Biên ARM64 Thật (`Redmi Note 8` · SD665)
*(Tổng hợp từ [outputs/tables/benchmark_results.csv](file:///d:/ComputerVision/outputs/tables/benchmark_results.csv) và [outputs/tables/edge_arm64_benchmark_redmi_note8.csv](file:///d:/ComputerVision/outputs/tables/edge_arm64_benchmark_redmi_note8.csv))*

| Mô hình 2D (`256×256`) | Tham số | Size ONNX | PC CPU x86 (ms) | **ARM64 · 1T (Ultra-Low)** | **ARM64 · 2T (≈ Orange Pi)** | **ARM64 · 4T (≈ Pi 4)** | **ARM64 · 8T (Phone)** | **RAM RSS (ARM64)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Standard 2D U-Net` (Baseline nặng)** | 31.04 M | 118.37 MB | 478.6 ms | **11.514 ms** (0.1 FPS) | **5.881 ms** (0.2 FPS) | **3.175 ms** (0.3 FPS) | **3.176 ms** (0.3 FPS) | 409 MB |
| **`Light Multi-Task 2D U-Net` (Đề xuất · FP32)** | **0.99 M** | **3.76 MB** | **36.4 ms** | **781 ms** (1.3 FPS) | **405 ms** (2.5 FPS) | **242 ms** (4.1 FPS) | **243 ms** (4.1 FPS) | **264 MB** |
| **`Light Multi-Task 2D U-Net` (Dynamic INT8)** | **0.99 M** | **1.03 MB** | 148.2 ms | 982 ms (1.0 FPS) | 630 ms (1.6 FPS) | 490 ms (2.0 FPS) | 489 ms (2.0 FPS) | **245 MB** |
| **`MobileNetV2` (FP32)** | 2.23 M | 8.43 MB | **4.9 ms** | 127 ms (7.9 FPS) | 67 ms (14.9 FPS) | **41 ms** (24.3 FPS) | **41 ms** (24.4 FPS) | 162 MB |
| **`Basic 4-Layer CNN` (FP32)** | 0.39 M | 1.49 MB | 8.4 ms | 216 ms (4.6 FPS) | 111 ms (9.0 FPS) | 62 ms (16.0 FPS) | 62 ms (16.0 FPS) | 157 MB |

*(Nhiệt độ SoC của `Redmi Note 8` giữ ổn định ở `37.0°C` xuyên suốt bài đo; toàn bộ 4/4 ca test sống `.mat`/`.png` qua LAN `172.20.8.120:8000` đều PASS.)*

---

### 5. RÚT RA KẾT LUẬN GÌ? (5 Kết luận Khoa học Cốt lõi)
1. **Hiệu quả vượt trội của kiến trúc gọn nhẹ trên thiết bị biên:** Ở tác vụ phân loại, `MobileNetV2` (`2.23M`) đạt **`93.86%`** (chỉ thấp hơn `ResNet50` nặng gấp `10.5×` đúng **`1.19%`**) nhưng chạy chỉ `41 ms` (`24.4 FPS`) trên chip ARM64. Ở tác vụ khoanh vùng đa nhiệm, `LightweightMultiTaskUNet2D` (`0.99M`, `3.76 MB`) **nhẹ hơn `96.8%` dung lượng**, **nhanh hơn `13.1× – 14.7×`** (`242 ms` vs `3.175 ms` ở 4T; `781 ms` vs `11.514 ms` ở 1T) và **tiết kiệm `35.4%` RAM** so với `Standard 2D U-Net (118.4 MB)`.
2. **Tiền xử lý y khoa đồng nhất quyết định sự ổn định của mô hình:** Chỉ cần đổi cách chuẩn hóa 16-bit → 8-bit (bỏ cắt phân vị `[1%, 99.5%]`), độ chính xác của mô hình `NaoU_App` tụt từ `99.53%` xuống `37.03%`. Chuỗi chuẩn hóa đồng nhất (`Percentile Clip + Otsu Brain Crop + Pad Square + CLAHE + ImageNet Norm`) giữ trọn `100%` mặt nạ khối u (`0/430` ca test lỗi) và nâng hiệu năng toàn pipeline.
3. **Bằng chứng định lượng về Data Bias & Lý do cần Federated Learning:** Bổ sung tiền xử lý đồng nhất + `JPEG Augmentation` đã kéo độ chính xác ngoại miền `Sartaj JPG` tăng mạnh **`+8.62%` đến `+12.94%`** (lên `54.31% – 58.63%`). Tuy nhiên khoảng cách còn lại so với nội miền (`93.86% – 95.05%`) chứng minh rõ hiện tượng *Single-source Class Confounding* khi 100% ảnh lành và ảnh bệnh đến từ 2 nguồn thiết bị chụp khác nhau → khẳng định giá trị thực tiễn của mở rộng **Federated Learning (`FedAvg`)** học đa bệnh viện mà không lộ ảnh bệnh nhân.
4. **Phát hiện thực nghiệm quan trọng về lượng tử hóa (Quantization):** Trên cả CPU x86 lẫn ARM64, **Dynamic INT8** giúp nén dung lượng giảm tới **`72.6%`** (`3.76 MB → 1.03 MB`) và giảm thêm `~20 MB` RAM nhưng bị chậm hơn `FP32` khoảng **`2× – 4×`** do overhead ép kiểu động → chứng minh cần áp dụng **Static INT8 (QDQ hiệu chuẩn trên Val)** và **`FP16`** khi dựng đường cong "Điểm vàng".
5. **So sánh 2 hướng triển khai thiết bị biên (Smartphone vs. SBC):** Thực nghiệm 2 chế độ trên cùng 1 phần cứng ARM64 cho thấy **Smartphone On-Device** tối ưu cho khám lưu động/tuyến xã (0 đồng, pin + màn hình sẵn, nhưng hạn chế tản nhiệt 24/7 và thiếu cổng LAN/PACS → khắc phục bằng `.apk` native + NNAPI), còn **Vi máy tính nhúng SBC (Orange Pi H618 / Raspberry Pi 4–5)** tối ưu cho phòng chụp cố định phục vụ nhiều máy trạm LAN & làm node `FedAvg` 24/7 (khắc phục chi phí bằng dòng H618 giá rẻ dưới 1 triệu + mô hình nén tại "Điểm vàng").

---

### 6. Ý NGHĨA GÌ?
- **Ý nghĩa khoa học (Học thuật):** Đề tài không dừng ở việc "lấy model có sẵn chạy đạt điểm cao" mà giải quyết trọn vẹn 3 bài toán học thuật có tính phản biện cao: **(i) Đánh giá trung thực chống Data Leakage theo `PID`**, **(ii) Định lượng & phân tích gốc rễ Data Bias ngoại miền**, và **(iii) Tối ưu đa nhiệm + lượng tử hóa `state_dict` trên phần cứng biên ARM64 thực tế**.
- **Ý nghĩa thực tiễn (Y tế tuyến cơ sở):** Chứng minh có thể triển khai hệ thống hỗ trợ sàng lọc u não 2D (Phân loại + Khoanh vùng + Đo diện tích) **100% offline, tốc độ `~0.24 giây/ảnh`, chi phí phần cứng bằng 0 (tận dụng smartphone cũ) hoặc dưới 1 triệu đồng (SBC giá rẻ)**, bảo vệ tuyệt đối quyền riêng tư dữ liệu bệnh án tại chỗ.
- **Ý nghĩa khi bảo vệ trước Hội đồng NCKH:** Nhóm vừa có **bảng số liệu thực nghiệm sâu** (4 model CNN, đối chứng Data Bias, benchmark đa tầng GPU/x86/ARM64), vừa có **3 sản phẩm demo sống** (Web XAI, App `.exe`, Smartphone 2 chế độ) và chủ động phân tích được hạn chế + hướng khắc phục của từng phương án.

---

### 7. KẾ HOẠCH DỨT ĐIỂM CÁC HẠNG MỤC CÒN LẠI (TRƯỚC HẠN 03/2027)
- [ ] **Chặng tiếp theo 1 (GĐ 3 & 4 — Khoanh vùng & Đa nhiệm):** Train thật `LightweightMultiTaskUNet2D` (`base_filters=32`) & `StandardUNet2D` trên GPU Quadro T1000 → lấy `Tumor-only Dice/IoU`, `No-Tumor FP Rate` và chỉ số XAI định lượng `Grad-CAM Energy-in-Mask (%)`.
- [ ] **Chặng tiếp theo 2 (GĐ 5 — Đường cong "Điểm vàng"):** Quét `base_filters ∈ {8, 16, 24, 32}` + xuất `ONNX FP32 / FP16 / Static-INT8 (QDQ)` → vẽ biểu đồ Pareto Dung lượng/Latency vs Accuracy/Dice và đẩy trọng số thật sang **`Redmi Note 8`** + đóng gói `.exe`.
- [ ] **Chặng tiếp theo 3 (GĐ 5B — Mở rộng điểm cộng):** Chạy mô phỏng `Federated Learning (FedAvg)` chia 3 bệnh viện theo `PID` (Non-IID) để hoàn thiện luận điểm khắc phục Data Bias.
- [ ] **Chặng cuối (GĐ 6):** Trích xuất trực tiếp toàn bộ bảng/biểu đồ từ `outputs/` và Mục IV này vào **Quyển Báo cáo Tổng kết & Bài báo Khoa học cấp Trường**.
