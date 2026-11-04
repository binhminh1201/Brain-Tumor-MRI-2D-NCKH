# 📘 CẨM NANG KIẾN THỨC CỐT LÕI: THUẬT TOÁN HỌC SÂU & THỊ GIÁC MÁY TÍNH TRONG CHẨN ĐOÁN U NÃO MRI 2D
*(Tài liệu nền tảng bắt buộc dành cho các thành viên trong nhóm đọc hiểu trước khi đi sâu vào thực nghiệm — Bám sát yêu cầu của Giảng viên hướng dẫn ngày 03/11/2026)*

---

## 🎯 MỤC ĐÍCH CỦA TÀI LIỆU NÀY
Trong buổi họp định hướng, Giảng viên hướng dẫn đã nhấn mạnh:
> *"Code thì AI có thể hỗ trợ viết rất nhanh, nhưng cả nhóm bắt buộc phải hiểu **bản chất cơ bản**: Model thực chất là cái gì? CNN và U-Net tính toán như thế nào? Feature là gì? Nén mô hình là nén cái gì và tại sao nén lại giảm độ chính xác? Khi đi bảo vệ, Hội đồng chỉ hỏi những câu bản chất đó để phân định giải cao thấp."*

Tài liệu này hệ thống hóa toàn bộ kiến thức cốt lõi thành **6 Học phần ngắn gọn, đi từ con số 0**, tập trung **90% vào bản chất Thuật toán & Mô hình**, và **10% góc nhìn tổng quát về Thiết bị biên**.

---

## 🧩 HỌC PHẦN 1: MÁY TÍNH "NHÌN" ẢNH MRI 2D & NHÃN DỮ LIỆU NHƯ THẾ NÀO?

### 1. Bản chất của bức ảnh MRI 2D
Với mắt người, ảnh chụp MRI là một tấm phim đen trắng. Nhưng với máy tính, một bức ảnh MRI 2D kích thước chuẩn $256 \times 256$ thực chất chỉ là **một bảng lưới (ma trận) gồm $256 \times 256 = 65.536$ ô số**:
* Mỗi ô nhỏ gọi là **1 điểm ảnh (Pixel)**.
* Giá trị mỗi ô nằm từ **`0` (màu đen tuyền)** đến **`255` (màu trắng sáng)**:
  * Nền ngoài hộp sọ: xấp xỉ `0`.
  * Nhu mô não bình thường: khoảng `70 – 120` (màu xám).
  * Khối u ngấm thuốc cản quang: thường sáng hơn, khoảng `180 – 250` (màu trắng sáng).
* Trước khi đưa vào mạng học sâu, ta chia toàn bộ các con số cho `255.0` để đưa về khoảng số thực nhỏ từ **`0.0` đến `1.0`** (giúp máy tính nhân chia không bị tràn số).

### 2. Hai loại "Đáp án mẫu" (Ground Truth Labels) dùng để dạy máy
Trong bộ dữ liệu **3.564 ảnh thật** của nhóm, mỗi bức ảnh MRI có **2 đáp án mẫu**:
1. **Nhãn Phân loại (Classification Label):** Là **1 con số nguyên duy nhất** đại diện cho loại bệnh của cả bức ảnh:
   * `0`: Bình thường (*No tumor*)
   * `1`: U thần kinh đệm (*Glioma*)
   * `2`: U màng não (*Meningioma*)
   * `3`: U tuyến yên (*Pituitary*)
2. **Nhãn Khoanh vùng (Segmentation Mask):** Là **một bức ảnh đen-trắng thứ hai có cùng kích thước $256 \times 256$** do bác sĩ vẽ tay:
   * Những pixel nào là mô não bình thường có giá trị = **`0` (Màu đen)**.
   * Những pixel nào thuộc vùng khối u có giá trị = **`1` (Màu trắng)**.

### 3. Thuật toán Tiền xử lý CLAHE (Tăng tương phản cục bộ & Giảm Data Bias)
* **Vấn đề (Data Bias):** Ảnh MRI chụp từ các máy khác nhau sẽ có độ sáng/tối lệch nhau. Nếu để nguyên ảnh thô, mô hình dễ bị "học tủ" theo độ sáng của một máy chụp cố định (*Bias*).
* **Giải pháp CLAHE (*Contrast Limited Adaptive Histogram Equalization*):** Chia bức ảnh $256 \times 256$ thành các ô lưới nhỏ ($8 \times 8$) và tự động kéo giãn độ chênh lệch sáng-tối trong từng ô nhỏ đó. Nhờ vậy, dù ảnh gốc hơi tối hay mờ, ranh giới khối u vẫn hiện lên sắc nét và đồng nhất trước khi đưa vào mô hình.

---

## 🧩 HỌC PHẦN 2: BẢN CHẤT CỦA "MODEL AI", THAM SỐ (`state_dict`) & ĐẶC TRƯNG (`FEATURE`)

Đây là câu hỏi thầy hướng dẫn nhắc nhiều nhất: **"Thực chất cái Model xuất ra nó là cái gì?"**

```mermaid
flowchart LR
    A["Ảnh MRI Đầu vào<br/>(Ma trận 256x256)"] --> B["Kiến trúc Mạng (CNN / U-Net)<br/>+ Bộ từ điển Tham số (state_dict)"]
    B --> C["Trích xuất Đặc trưng (Features)<br/>& Đối chiếu Mẫu (Patterns)"]
    C --> D["Đầu ra: Loại u (96%)<br/>+ Mặt nạ vùng u (Mask)"]
```

1. **Phân biệt "Kiến trúc mạng" và "Model (`state_dict`)":**
   * **Kiến trúc mạng (Architecture — viết trong file `.py`):** Giống như một công thức hàm số $y = w_1 x_1 + w_2 x_2 + b$ mà các hệ số $w_1, w_2, b$ lúc đầu chỉ là các con số điền bừa (ngẫu nhiên).
   * **Bộ tham số / Từ điển trạng thái (`state_dict` — lưu trong file `.pth` hoặc `.onnx`):** Sau khi cho mạng học qua 3.564 bức ảnh MRI, máy tính tìm ra được bộ hệ số $w_1, w_2, \dots, w_n$ chuẩn xác nhất. Trong PyTorch, tập hợp hàng triệu con số thập phân đó được lưu dưới dạng một từ điển gọi là **`state_dict` (State Dictionary)**.
   * 👉 **Chốt lại:** Một "Model AI" sau khi huấn luyện xong thực chất chính là **bộ từ điển các con số tham số (`state_dict`)** gắn với công thức tính của mạng đó!
2. **`Feature` (Đặc trưng) và `Pattern` (Mẫu) là gì?**
   * Trong AI nhận diện ảnh, **`Feature` dịch là "Đặc trưng hình ảnh"** (tuyệt đối không dịch là "chức năng").
   * Khi đưa bức ảnh MRI vào, mô hình dùng bộ tham số `state_dict` để biến đổi bức ảnh thành một dãy số đại diện cho các **Đặc trưng (`Features`)**:
     * *Đặc trưng cấp thấp (ở các lớp đầu):* Cạnh ngang, cạnh dọc, đường cong hộp sọ, đốm sáng.
     * *Đặc trưng cấp cao (ở các lớp sâu):* Hình dạng khối u (tròn đều hay tua gai), kết cấu bề mặt khối u, vị trí khối u (nằm sát vỏ não hay nằm ở tuyến yên đáy sọ).
   * Cuối cùng, mô hình so sánh các *Features* vừa rút ra được xem **khớp với `Pattern` (Mẫu quy luật) của loại u nào nhất** để đưa ra kết luận.

---

## 🧩 HỌC PHẦN 3: THUẬT TOÁN MẠNG TÍCH CHẬP 2D (CNN — DÙNG ĐỂ PHÂN LOẠI U)

Mạng **CNN (Convolutional Neural Network)** được xây dựng từ 4 viên gạch toán học cơ bản nối tiếp nhau:

### 1. Phép Tích chập 2D (`Conv2d` — Cái kính lúp dò tìm đặc trưng)
* Máy tính dùng những ma trận vuông nhỏ kích thước $3 \times 3$ gọi là **Bộ lọc (Filter / Kernel)** — bên trong chứa 9 con số tham số $w$.
* Bộ lọc $3 \times 3$ này trượt lần lượt từ trái sang phải, từ trên xuống dưới khắp bức ảnh MRI. Tại mỗi vị trí, nó lấy 9 số của bộ lọc nhân tương ứng với 9 điểm ảnh rồi cộng tổng lại thành **1 con số duy nhất**.
* Mỗi bộ lọc đóng vai trò như một "chuyên gia": Bộ lọc số 1 chuyên phát hiện viền dọc, bộ lọc số 2 chuyên phát hiện vùng u sáng trắng... Kết quả tạo ra các **Bản đồ đặc trưng (Feature Maps)**.

### 2. Chuẩn hóa (`BatchNorm2d`) & Hàm kích hoạt (`ReLU`)
* **`BatchNorm2d`:** Giữ cho các con số sau khi nhân tích chập không bị vọt lên quá lớn hoặc quá nhỏ, giúp mạng học nhanh và ổn định.
* **`ReLU` ($\text{ReLU}(x) = \max(0, x)$):** Quy tắc cực kỳ đơn giản: **Số nào dương thì giữ nguyên, số nào âm thì biến thành `0`**. Nó giúp xóa bỏ các vùng tín hiệu nhiễu không liên quan và chỉ giữ lại các đặc trưng dương nổi bật.

### 3. Phép Gộp cực đại (`MaxPool2d` — Thu nhỏ ảnh để lấy ý chính)
* Cứ mỗi cụm ô vuông $2 \times 2$ điểm ảnh, phép `MaxPool2d` chỉ **chọn giữ lại 1 con số lớn nhất** và bỏ 3 số còn lại.
* **Tác dụng:** Làm kích thước bức ảnh giảm đi một nửa sau mỗi chặng ($256 \times 256 \rightarrow 128 \times 128 \rightarrow 64 \times 64 \rightarrow 32 \times 32 \rightarrow 16 \times 16$). Nhờ đó số phép tính giảm đi 4 lần mỗi chặng và mô hình nhìn được bức tranh toàn cục của cả hộp sọ.

### 4. Lớp Phân loại cuối cùng (`Linear / Fully Connected` + `Softmax`)
* Ở chặng cuối cùng, bản đồ đặc trưng được ép phẳng thành một dãy số duy nhất và đi qua lớp `Linear` để tính ra **4 điểm số** tương ứng với 4 lớp (*No tumor, Glioma, Meningioma, Pituitary*).
* Hàm **`Softmax`** chuyển 4 điểm số đó thành **4 tỷ lệ phần trăm có tổng bằng $100\%$** (ví dụ: `[1%, 2%, 96%, 1%]` $\rightarrow$ Kết luận: Lớp số 2 — *U màng não* với độ tin cậy $96\%$).

---

## 🧩 HỌC PHẦN 4: THUẬT TOÁN MẠNG CHỮ U (2D U-NET & ĐA NHIỆM — DÙNG ĐỂ KHOANH VÙNG U)

### 1. Tại sao CNN thường không vẽ được viền khối u mà phải cần U-Net?
Vì mạng CNN cứ đi qua `MaxPool2d` là ảnh lại bị thu nhỏ đi ($256 \rightarrow 16$). Đến cuối mạng CNN, nó biết chắc chắn *"Trong ảnh có u màng não"*, nhưng bức ảnh đã bị nén nhỏ xíu nên không thể chỉ ra chính xác từng pixel đường viền khối u trên ảnh gốc $256 \times 256$.

### 2. Cấu trúc đối xứng của mạng U-Net 2D
Để giải quyết việc đó, **U-Net** thiết kế đường đi của bức ảnh theo đúng hình chữ **U**:

```mermaid
flowchart LR
    subgraph Nhánh_Trái ["1. Nhánh Trái (Encoder - Thu nhỏ)"]
        E1["256x256"] --> E2["128x128"] --> E3["64x64"] --> E4["32x32"]
    end
    subgraph Đáy_U ["2. Đáy Chữ U (Bottleneck)"]
        B["16x16<br/>(Đặc trưng cô đọng nhất)"]
    end
    subgraph Nhánh_Phải ["3. Nhánh Phải (Decoder - Phóng to)"]
        D4["32x32"] --> D3["64x64"] --> D2["128x128"] --> D1["Mặt nạ Mask<br/>256x256"]
    end
    E4 --> B --> D4
    B -.->|"Nhánh Phân loại (Đa nhiệm)"| CLS["Kết luận 4 Lớp U<br/>(No tumor / Glioma / Meningioma / Pituitary)"]
    E1 -.->|"Skip Connection"| D1
    E2 -.->|"Skip Connection"| D2
    E3 -.->|"Skip Connection"| D3
    E4 -.->|"Skip Connection"| D4
```

* **Phần 1 — Nhánh bên trái (Encoder / Nhánh thu hẹp):** Giống hệt mạng CNN ở Học phần 3! Dùng `Conv2d` + `MaxPool2d` thu nhỏ ảnh từ $256 \times 256$ xuống $16 \times 16$ để hiểu ngữ cảnh *"Khối u nằm ở khu vực nào?"*.
* **Phần 2 — Nhánh bên phải (Decoder / Nhánh mở rộng):** Làm ngược lại với nhánh trái! Dùng phép **Giải tích chập (`ConvTranspose2d`) hoặc Nội suy phóng to (`Upsample`)** để bung bức ảnh từ $16 \times 16$ lớn dần trở lại kích thước $256 \times 256$. Tại đầu ra cuối cùng, hàm `Sigmoid` chấm điểm cho từng pixel từ `0.0` đến `1.0` (pixel nào $> 0.5$ thì tô màu trắng = Khối u!).
* **Phần 3 — Đường nối tắt (`Skip Connections` — Mũi tên nét đứt ngang):** Khi thu nhỏ ảnh ở nhánh trái, các chi tiết viền mảnh bị mất đi. U-Net bắc các cây cầu nối ngang để **ghép (Concatenate) bản đồ chi tiết ở nhánh trái sang nhánh phải**, giúp đường viền khối u vẽ ra sắc nét đến từng milimet!

### 3. Kiến trúc Đa nhiệm (`Multi-Task U-Net`) của nhóm hoạt động thế nào?
* Thay vì phải chạy 1 mạng CNN riêng để phân loại rồi mới chạy 1 mạng U-Net riêng để khoanh vùng (tốn gấp đôi thời gian và bộ nhớ), nhóm gắn luôn **1 nhánh Phân loại nhỏ (`Classification Head`) ngay tại Đáy chữ U (`Bottleneck` $16 \times 16$)**.
* Nhờ vậy, chỉ trong **1 lần đưa ảnh vào duy nhất**, mô hình vừa xuất ra **Nhãn phân loại 4 lớp u** ở đáy chữ U, vừa xuất ra **Mặt nạ khoanh vùng khối u** ở đỉnh nhánh phải!

---

## 🧩 HỌC PHẦN 5: CÁCH MÔ HÌNH "TỰ HỌC" (HÀM MẤT MÁT & ĐỘ ĐO ĐÁNH GIÁ)

### 1. Chu trình tự học trong 1 vòng lặp (Training Loop)
Máy tính học qua 4 bước lặp đi lặp lại:
1. **Đoán thử (`Forward Pass`):** Đưa ảnh MRI vào mô hình để nhận kết quả dự đoán.
2. **Chấm điểm sai số (`Loss Function` - Hàm mất mát):** So sánh kết quả mô hình đoán với đáp án thật của bác sĩ xem **sai lệch bao nhiêu**. Sai càng nhiều thì `Loss` càng lớn; đoán càng chuẩn thì `Loss` tiến dần về `0`.
3. **Tìm nguyên nhân sai (`Backward Pass / Backpropagation`):** Tính đạo hàm ngược từ cuối mạng về đầu mạng để biết tham số nào trong `state_dict` làm kết quả bị sai.
4. **Sửa sai (`Optimizer - AdamW`):** Tinh chỉnh các con số trong `state_dict` một bước nhỏ (`Learning Rate`) để lần đoán sau chính xác hơn.

### 2. Hai chỉ số và Hàm mất mát bắt buộc phải thuộc công thức
Khi khoanh vùng khối u trên ảnh MRI $256 \times 256$, khối u thường rất nhỏ (chỉ chiếm 2%–5% diện tích ảnh, 95% còn lại là nền đen). Nếu chỉ đếm số pixel đoán đúng bình thường, mô hình chỉ cần đoán "cả bức ảnh toàn màu đen" là đã đúng 95% rồi!

Vì vậy, trong Y khoa bắt buộc phải dùng chỉ số **Dice Score (Hệ số tương đồng Dice)** và **IoU (Intersection over Union)** — chỉ tính độ trùng khớp giữa **vùng u mô hình đoán ($A$)** và **vùng u thật bác sĩ vẽ ($B$)**:

$$\text{Dice Score} = \frac{2 \times |A \cap B|}{|A| + |B|} \quad ; \quad \text{IoU} = \frac{|A \cap B|}{|A \cup B|}$$

* Trong đó $|A \cap B|$ là phần diện tích khối u mà mô hình và bác sĩ **cùng tô trùng lên nhau**.
* Nếu khoanh vùng trùng khớp hoàn toàn 100% với bác sĩ: $\text{Dice} = 1.0$ ($100\%$). Trong đề tài NCKH, đạt **$\text{Dice} > 80\%$** và **Phân loại $\text{Accuracy} > 90\%$** là kết quả rất tốt!
* Hàm mất mát khi huấn luyện U-Net kết hợp cả 2: $\mathcal{L}_{seg} = 0.5 \times \mathcal{L}_{BCE} + 0.5 \times (1 - \text{Dice})$.

---

## 🧩 HỌC PHẦN 6: THUẬT TOÁN LÀM NHẸ, NÉN MÔ HÌNH & GÓC NHÌN TỔNG QUÁT VỀ THIẾT BỊ BIÊN

Phần này giải quyết câu hỏi lớn thứ hai của thầy hướng dẫn: **"Làm sao để mô hình nhẹ đi và tìm Điểm vàng (Sweet Spot) khi nén như thế nào?"**

### 1. Làm nhẹ ngay từ thuật toán: Tích chập tách chiều (`Depthwise Separable Convolution`)
Trong mô hình `Standard U-Net` truyền thống, bộ tham số `state_dict` nặng tới **31 triệu tham số (~118 MB)** vì mỗi bộ lọc tích chập phải nhân xuyên qua toàn bộ các kênh cùng một lúc.
* Trong mô hình đề xuất [`LightweightMultiTaskUNet2D`](file:///d:/ComputerVision/src/models/unet_2d.py) và `MobileNetV2`, nhóm thay tích chập thường bằng **Tích chập tách chiều (chia làm 2 bước nhỏ)**:
  1. **Depthwise Conv:** Lọc không gian $3 \times 3$ trên từng kênh riêng lẻ.
  2. **Pointwise Conv:** Dùng bộ lọc siêu nhỏ $1 \times 1$ để trộn các kênh lại.
* **Hiệu quả toán học:** Số lượng tham số giảm từ **31 triệu xuống chỉ còn 0.99 triệu tham số (giảm 96.8%)**, dung lượng từ **118 MB xuống còn 3.76 MB** mà vẫn giữ nguyên cấu trúc chữ U!

### 2. Thuật toán Nén mô hình sau huấn luyện (`Quantization` - Lượng tử hóa bộ tham số `state_dict`)
Sau khi đã có bộ từ điển tham số `state_dict`, ta có thể nén nhỏ thêm 2–4 lần nữa bằng thuật toán **Lượng tử hóa (`Quantization`)**:
* **Bản gốc (`FP32` - 32-bit Floating Point):** Mỗi tham số trong `state_dict` là một số thập phân dài tốn 32 bit bộ nhớ (ví dụ: `0.14285714`).
* **Bản nén (`FP16` / `INT8` - 16-bit hoặc 8-bit Integer):** Quy đổi và làm tròn các tham số gần nhau về thang số 16-bit hoặc số nguyên 8-bit từ `-128` đến `127`.
* **Sự đánh đổi (Trade-off) & Tìm "Điểm vàng" (Đúng ý thầy hướng dẫn):**
  * Khi làm tròn số hoặc gộp tham số quá mạnh, các đặc trưng nhỏ (*fine-grained features*) bị mờ đi $\rightarrow$ Độ chính xác giảm xuống.
  * **Mục tiêu thực nghiệm của nhóm:** So sánh 3 mốc (`Baseline Nặng FP32` vs. `Lightweight Đề xuất FP32` vs. `Lightweight Nén INT8`) để chứng minh Điểm vàng nằm ở chỗ: **Dung lượng giảm từ 118 MB xuống 1–3.7 MB, tốc độ nhanh gấp 13 lần, nhưng Accuracy/Dice chỉ xê dịch 1%–3%!**

### 3. Góc nhìn Tổng quát về Thiết bị Biên (Edge Device Overview)
*(Hai thành viên làm thuật toán chỉ cần nắm bức tranh tổng quát 3 ý này, phần cấu hình giao thức chi tiết sẽ do trưởng nhóm đảm nhận sau)*:
1. **Thiết bị biên trong y tế là gì?** Là máy tính văn phòng cấu hình thấp của bác sĩ tại phòng khám tuyến cơ sở (chỉ có CPU, không có GPU rời) hoặc một bo mạch máy tính nhúng nhỏ (như Raspberry Pi / Jetson Nano) đặt ngay cạnh máy chụp MRI.
2. **Cách mô hình chạy trên Thiết bị biên (Chế độ Độc lập - On-device Inference):**
   * Mô hình sau khi huấn luyện và nén xong được xuất ra 1 file chuẩn **`.onnx`** (chứa công thức mạng + từ điển `state_dict` đã nén).
   * File `.onnx` này được nhúng thẳng vào phần mềm trên thiết bị biên. Khi bác sĩ đưa ảnh MRI 2D vào, thiết bị biên tự tính toán trên CPU trong **~36 mili-giây** và hiện kết quả ngay tại chỗ, không cần gửi ảnh bệnh nhân qua Internet.
3. **Cách các Thiết bị biên phối hợp với nhau (Nếu mở rộng sang Federated Learning - Học liên kết):**
   * Nếu có nhiều thiết bị biên đặt tại nhiều bệnh viện (Viện A, Viện B, Viện C), các thiết bị biên **tuyệt đối không gửi ảnh MRI bệnh nhân lên Server** (để bảo mật bệnh án).
   * Định kỳ, mỗi thiết bị biên chỉ gửi **bộ từ điển tham số (`state_dict`)** của mình lên máy chủ tổng hợp (**Aggregator**). Máy chủ cộng trung bình các bộ tham số đó (**FedAvg**) rồi gửi bản cập nhật thông minh hơn về lại cho các thiết bị biên.

---

## ✅ CHECKLIST TỰ KIỂM TRA CHO CÁC THÀNH VIÊN SAU KHI ĐỌC XONG
Sau khi đọc xong tài liệu này, mỗi thành viên hãy tự trả lời nhẩm 5 câu hỏi sau (nếu trả lời trôi chảy là bạn đã hoàn toàn làm chủ nền tảng đề tài!):
1. Ảnh MRI 2D đưa vào mô hình có kích thước bao nhiêu? Nhãn Phân loại khác Nhãn Khoanh vùng (Mask) ở điểm nào?
2. File mô hình xuất ra sau khi train thực chất lưu cái gì bên trong (`state_dict`)? Chữ `Feature` nghĩa là gì?
3. Nhánh trái (Encoder), Nhánh phải (Decoder) và Đường nối tắt (Skip Connection) của U-Net dùng để làm gì?
4. Tại sao đo chất lượng khoanh vùng khối u phải dùng chỉ số **Dice Score** mà không đếm phần trăm pixel thông thường?
5. Làm nhẹ và nén mô hình bằng **Tích chập tách chiều** + **Lượng tử hóa (`FP32` $\rightarrow$ `INT8`)** giúp ích gì cho thiết bị biên, và tại sao phải tìm "Điểm vàng" khi nén?
