"""
Kịch bản xuất tài liệu "Cẩm Nang Kiến Thức Thuật Toán Cốt Lõi NCKH U Não MRI 2D"
ra định dạng PDF chuẩn A4 sắc nét trên màn hình Desktop.
"""

from pathlib import Path
import shutil
import subprocess

HTML_CONTENT = """<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8">
<title>Cẩm Nang Kiến Thức Thuật Toán Cốt Lõi - NCKH U Não MRI 2D</title>
<style>
    @page {
        size: A4;
        margin: 18mm 18mm 18mm 18mm;
    }
    body {
        font-family: "Times New Roman", Times, serif;
        font-size: 12pt;
        line-height: 1.48;
        color: #1f2937;
        margin: 0;
        padding: 0;
    }
    .header-box {
        text-align: center;
        border-bottom: 2px solid #1e3a8a;
        padding-bottom: 12px;
        margin-bottom: 18px;
    }
    .header-box h1 {
        font-size: 16pt;
        color: #1e3a8a;
        margin: 0 0 6px 0;
        text-transform: uppercase;
        letter-spacing: 0.3px;
    }
    .header-box .subtitle {
        font-size: 11.5pt;
        font-style: italic;
        color: #4b5563;
        margin: 0;
    }
    .callout {
        background-color: #eff6ff;
        border-left: 4px solid #1d4ed8;
        padding: 10px 14px;
        margin: 12px 0 16px 0;
        border-radius: 4px;
        font-size: 11.5pt;
    }
    h2 {
        font-size: 13.5pt;
        color: #1e3a8a;
        background-color: #f1f5f9;
        padding: 6px 10px;
        border-left: 5px solid #1e3a8a;
        margin-top: 18px;
        margin-bottom: 10px;
        page-break-after: avoid;
    }
    h3 {
        font-size: 12pt;
        color: #0f172a;
        margin-top: 12px;
        margin-bottom: 6px;
        page-break-after: avoid;
    }
    p {
        margin: 6px 0;
        text-align: justify;
    }
    ul, ol {
        margin: 6px 0 10px 0;
        padding-left: 22px;
    }
    li {
        margin-bottom: 5px;
        text-align: justify;
    }
    code {
        font-family: Consolas, "Courier New", monospace;
        background-color: #f3f4f6;
        padding: 1px 5px;
        border-radius: 3px;
        font-size: 10.5pt;
        color: #b91c1c;
    }
    .formula-box {
        background-color: #f8fafc;
        border: 1px solid #cbd5e1;
        padding: 10px;
        text-align: center;
        font-weight: bold;
        font-size: 12pt;
        margin: 10px 0;
        border-radius: 4px;
    }
    .diagram-box {
        border: 1px solid #94a3b8;
        background-color: #f8fafc;
        padding: 12px;
        margin: 12px 0;
        border-radius: 6px;
        text-align: center;
        font-size: 11pt;
    }
    .diagram-flow {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 6px;
        margin-top: 8px;
    }
    .step-node {
        background: #ffffff;
        border: 1.5px solid #1e3a8a;
        border-radius: 5px;
        padding: 6px 8px;
        flex: 1;
        font-size: 10.5pt;
    }
    .arrow {
        font-weight: bold;
        color: #1e3a8a;
        font-size: 14pt;
    }
    table {
        width: 100%;
        border-collapse: collapse;
        margin: 12px 0;
        font-size: 11pt;
    }
    th, td {
        border: 1px solid #94a3b8;
        padding: 7px 9px;
        text-align: left;
        vertical-align: top;
    }
    th {
        background-color: #1e3a8a;
        color: #ffffff;
        font-weight: bold;
    }
    tr:nth-child(even) td {
        background-color: #f8fafc;
    }
</style>
</head>
<body>

<div class="header-box">
    <h1>CẨM NANG KIẾN THỨC THUẬT TOÁN CỐT LÕI (TỪ CƠ BẢN ĐẾN TỐI ƯU)<br/>ĐỀ TÀI NCKH: PHÁT HIỆN, KHOANH VÙNG & PHÂN LOẠI U NÃO TRÊN ẢNH MRI 2D</h1>
    <p class="subtitle">Tài liệu nền tảng dành cho các thành viên nhóm nghiên cứu — Bám sát định hướng của Giảng viên hướng dẫn</p>
</div>

<div class="callout">
    <strong>🎯 Mục tiêu tài liệu:</strong> Giúp các thành viên trong nhóm nắm vững <strong>100% bản chất thuật toán từ con số 0</strong> (Ảnh số 2D, bộ tham số <code>state_dict</code>, đặc trưng <code>Feature</code>, mạng phân loại <code>CNN</code>, mạng khoanh vùng đa nhiệm <code>2D U-Net</code>, hàm mất mát <code>Dice Loss</code> và thuật toán <code>Nén mô hình</code>), kèm góc nhìn tổng quát về triển khai trên <strong>Thiết bị biên</strong> để tự tin thực nghiệm và trả lời Hội đồng bảo vệ NCKH.
</div>

<h2>HỌC PHẦN 1: MÁY TÍNH "NHÌN" ẢNH MRI 2D & TIỀN XỬ LÝ NHƯ THẾ NÀO?</h2>

<h3>1. Bản chất của bức ảnh số MRI 2D (256 × 256)</h3>
<ul>
    <li>Với mắt người, ảnh chụp cộng hưởng từ (MRI) là một tấm phim đen trắng. Nhưng với máy tính, một bức ảnh MRI 2D kích thước chuẩn <code>256 × 256</code> thực chất là <strong>một bảng lưới (ma trận) gồm 256 × 256 = 65.536 con số</strong> (mỗi ô gọi là 1 điểm ảnh — <em>Pixel</em>).</li>
    <li>Giá trị mỗi pixel biểu thị cường độ sáng từ <strong>0 (màu đen tuyền)</strong> đến <strong>255 (màu trắng sáng)</strong>:
        <ul>
            <li>Nền ngoài hộp sọ: xấp xỉ <code>0</code>.</li>
            <li>Nhu mô não lành: khoảng <code>70 – 120</code> (màu xám).</li>
            <li>Khối u ngấm thuốc cản quang: thường sáng rõ khoảng <code>180 – 250</code>.</li>
        </ul>
    </li>
    <li>Trước khi đưa vào mạng học sâu, các con số này được chia cho <code>255.0</code> để chuẩn hóa về đoạn số thực nhỏ <code>[0.0, 1.0]</code> giúp phép nhân ma trận ổn định.</li>
</ul>

<h3>2. Hai loại "Đáp án mẫu" (Ground Truth Labels) dùng để dạy máy</h3>
<p>Trong bộ dữ liệu <strong>3.564 ảnh MRI 2D bệnh nhân thật</strong> (Figshare + Sartaj) của nhóm, mỗi bức ảnh có 2 loại nhãn đáp án:</p>
<ol>
    <li><strong>Nhãn Phân loại (Classification Label):</strong> Là <strong>1 con số nguyên duy nhất</strong> cho biết cả bức ảnh thuộc nhóm nào trong 4 lớp: <code>0: Bình thường (No tumor)</code>, <code>1: U thần kinh đệm (Glioma)</code>, <code>2: U màng não (Meningioma)</code>, <code>3: U tuyến yên (Pituitary)</code>.</li>
    <li><strong>Nhãn Khoanh vùng (Segmentation Mask):</strong> Là <strong>1 bức ảnh nhị phân đen-trắng thứ hai có cùng kích thước 256 × 256</strong> do bác sĩ vẽ tay: điểm ảnh nào là mô não bình thường mang giá trị <code>0</code> (màu đen), điểm ảnh nào thuộc vùng khối u mang giá trị <code>1</code> (màu trắng).</li>
</ol>

<h3>3. Thuật toán Tiền xử lý CLAHE & Giảm thiên lệch dữ liệu (Data Bias)</h3>
<ul>
    <li><strong>Hiện tượng Data Bias (Thiên lệch dữ liệu):</strong> Ảnh MRI chụp từ các bệnh viện hoặc dòng máy khác nhau sẽ có độ sáng/độ tương phản lệch nhau. Nếu học trực tiếp trên ảnh thô, mô hình dễ bị "học tủ" theo độ sáng của một máy chụp cố định.</li>
    <li><strong>Thuật toán CLAHE (Contrast Limited Adaptive Histogram Equalization):</strong> Chia bức ảnh 256 × 256 thành các ô lưới nhỏ (8 × 8) và cân bằng sáng cục bộ trong từng ô, giúp làm nổi bật ranh giới khối u đồng nhất giữa các ảnh.</li>
</ul>

<h2>HỌC PHẦN 2: BẢN CHẤT CỦA "MODEL AI", TỪ ĐIỂN THAM SỐ (state_dict) & FEATURE</h2>

<div class="diagram-box">
    <strong>Luồng hoạt động cốt lõi bên trong một Mô hình Học sâu (Model AI)</strong>
    <div class="diagram-flow">
        <div class="step-node"><strong>1. Ảnh MRI 2D</strong><br/>Ma trận 256×256</div>
        <div class="arrow">➔</div>
        <div class="step-node"><strong>2. Kiến trúc mạng + state_dict</strong><br/>Nhân ma trận với bộ tham số</div>
        <div class="arrow">➔</div>
        <div class="step-node"><strong>3. Rút trích Features</strong><br/>So khớp với Mẫu (Pattern)</div>
        <div class="arrow">➔</div>
        <div class="step-node"><strong>4. Kết quả Chẩn đoán</strong><br/>Loại u (%) + Mặt nạ Mask</div>
    </div>
</div>

<ul>
    <li><strong>Phân biệt "Kiến trúc mạng" và "Model (state_dict)":</strong>
        <ul>
            <li><strong>Kiến trúc mạng (Architecture — viết trong code Python):</strong> Là bộ khung công thức toán học (tương tự hàm số <em>y = w₁x₁ + w₂x₂ + b</em>) mà ban đầu các hệ số <em>w</em> được khởi tạo ngẫu nhiên.</li>
            <li><strong>Từ điển tham số (<code>state_dict</code> — lưu trong file <code>.pth</code> / <code>.onnx</code>):</strong> Sau khi huấn luyện qua 3.564 bức ảnh, máy tính tìm ra bộ hệ số <em>w</em> chuẩn xác nhất. Toàn bộ danh sách hàng triệu con số thập phân đó được gọi là <strong>State Dictionary (<code>state_dict</code>)</strong>. Như vậy, <strong>Model xuất ra thực chất chính là một bộ từ điển các con số tham số!</strong></li>
        </ul>
    </li>
    <li><strong><code>Feature</code> (Đặc trưng) và <code>Pattern</code> (Mẫu quy luật) là gì?</strong>
        <ul>
            <li>Trong Thị giác máy tính, <strong><code>Feature</code> dịch là "Đặc trưng hình ảnh"</strong> (không phải "chức năng phần mềm").</li>
            <li>Khi ảnh MRI đi qua các lớp mạng, nó được biến đổi thành các vector <strong>Đặc trưng (Features)</strong>: từ đặc trưng bậc thấp (<em>cạnh, đường viền sáng tối</em>) đến đặc trưng bậc cao (<em>hình dáng tròn hay tua gai của u, vị trí nằm ở rìa hộp sọ hay đáy sọ</em>). Cuối cùng, mô hình đối chiếu các đặc trưng đó xem gần giống với <strong>Mẫu (Pattern)</strong> của loại u nào nhất.</li>
        </ul>
    </li>
</ul>

<h2>HỌC PHẦN 3: THUẬT TOÁN MẠNG TÍCH CHẬP 2D (CNN — DÙNG ĐỂ PHÂN LOẠI 4 LỚP U)</h2>

<p>Mạng <strong>CNN (Convolutional Neural Network)</strong> thực hiện phân loại ảnh thông qua 4 phép toán nối tiếp:</p>
<ol>
    <li><strong>Phép Tích chập 2D (<code>Conv2d</code> — Kính lúp dò tìm đặc trưng):</strong> Dùng các ma trận lọc vuông nhỏ <code>3 × 3</code> (gọi là <em>Kernel / Filter</em> chứa 9 tham số <em>w</em>) trượt qua từng góc của bức ảnh MRI, thực hiện nhân-cộng tương ứng để tạo ra các <strong>Bản đồ đặc trưng (Feature Maps)</strong>.</li>
    <li><strong>Chuẩn hóa (<code>BatchNorm2d</code>) & Hàm kích hoạt (<code>ReLU</code>):</strong> Hàm <code>ReLU(x) = max(0, x)</code> giữ nguyên các giá trị dương và biến mọi giá trị âm (nhiễu nền) thành số <code>0</code>.</li>
    <li><strong>Phép Gộp cực đại (<code>MaxPool2d</code> — Thu nhỏ ảnh để lấy ý chính):</strong> Trong mỗi cụm ô vuông <code>2 × 2</code>, chỉ giữ lại 1 con số lớn nhất. Bức ảnh thu nhỏ dần (<code>256 → 128 → 64 → 32 → 16</code>) giúp giảm khối lượng tính toán và mở rộng tầm nhìn bao quát toàn hộp sọ.</li>
    <li><strong>Lớp Kết nối đầy đủ (<code>Linear</code>) & Hàm <code>Softmax</code>:</strong> Chuyển vector đặc trưng cuối cùng thành 4 con số xác suất có tổng bằng <strong>100%</strong> tương ứng với 4 lớp (ví dụ: <em>U màng não: 96%, U thần kinh đệm: 2%, U tuyến yên: 1%, Bình thường: 1%</em>).</li>
</ol>

<h2>HỌC PHẦN 4: THUẬT TOÁN MẠNG CHỮ U (2D U-NET & ĐA NHIỆM — KHOANH VÙNG TỪNG PIXEL)</h2>

<h3>1. Cấu trúc 3 phần tạo nên hình chữ U của mạng U-Net 2D</h3>
<p>Vì mạng CNN thông thường thu nhỏ bức ảnh lại nên không vẽ được đường viền khối u sắc nét trên ảnh gốc <code>256 × 256</code>. Mạng <strong>U-Net</strong> giải quyết triệt để bằng thiết kế đối xứng hình chữ U:</p>
<ul>
    <li><strong>Nhánh bên trái (Encoder — Nhánh thu hẹp):</strong> Bản chất chính là một mạng CNN! Dùng <code>Conv2d + MaxPool2d</code> thu nhỏ ảnh từ <code>256 × 256</code> xuống <code>16 × 16</code> tại đáy chữ U (<em>Bottleneck</em>) để nắm bắt ngữ cảnh <em>"Khối u đang nằm ở vùng nào?"</em>.</li>
    <li><strong>Nhánh bên phải (Decoder — Nhánh mở rộng):</strong> Thực hiện quá trình ngược lại bằng phép <strong>Giải tích chập (<code>ConvTranspose2d</code>) hoặc Nội suy phóng to (<code>Upsample</code>)</strong>, bung bức ảnh từ <code>16 × 16</code> lớn dần trở lại kích thước <code>256 × 256</code> để chấm điểm từng pixel (gần <code>1.0</code> là khối u, gần <code>0.0</code> là não lành).</li>
    <li><strong>Đường nối tắt (<code>Skip Connections</code> — Cầu nối ngang):</strong> Nối trực tiếp các tầng ở nhánh trái sang các tầng tương ứng ở nhánh phải để truyền nguyên vẹn chi tiết biên sắc nét sang ảnh phóng to, giúp đường viền khối u không bị mờ.</li>
</ul>

<h3>2. Kiến trúc Đa nhiệm (Multi-Task 2D U-Net) của nhóm</h3>
<p>Thay vì phải lưu và chạy 2 mô hình riêng rẽ (1 CNN + 1 U-Net tốn gấp đôi bộ nhớ), nhóm gắn trực tiếp một <strong>Nhánh Phân loại (Classification Head) ngay tại Đáy chữ U (Bottleneck 16 × 16)</strong>. Nhờ vậy, chỉ với <strong>1 mô hình duy nhất</strong>, hệ thống vừa xuất ra <strong>Nhãn phân loại 4 lớp u</strong>, vừa xuất ra <strong>Mặt nạ khoanh vùng khối u 256 × 256</strong>.</p>

<h2>HỌC PHẦN 5: CÁCH MÔ HÌNH TỰ HỌC (LOSS FUNCTION) & CHỈ SỐ DICE SCORE</h2>

<ul>
    <li><strong>Vòng lặp tự học (Training Loop):</strong> Gồm 4 bước lặp lại qua từng lô ảnh (Batch): <em>(1) Đoán thử (Forward)</em> ➔ <em>(2) Tính sai số so với đáp án bác sĩ (Loss Function)</em> ➔ <em>(3) Tính đạo hàm ngược tìm tham số gây sai (Backward)</em> ➔ <em>(4) Tinh chỉnh bộ tham số <code>state_dict</code> (Optimizer AdamW)</em>.</li>
    <li><strong>Tại sao khoanh vùng khối u bắt buộc dùng chỉ số <code>Dice Score</code> và hàm lỗi <code>BCE + Dice Loss</code>?</strong>
        <p>Trên ảnh MRI, diện tích khối u thường chỉ chiếm 2% – 5% bức ảnh (95% còn lại là nền đen). Nếu tính tỷ lệ pixel đúng thông thường, một mô hình đoán toàn bộ ảnh màu đen cũng đạt độ chính xác 95%! Do đó, y khoa bắt buộc dùng <strong>Hệ số tương đồng Dice (Dice Similarity Coefficient)</strong> chỉ đo độ trùng khớp giữa <strong>Vùng u AI tô (A)</strong> và <strong>Vùng u bác sĩ vẽ (B)</strong>:</p>
    </li>
</ul>

<div class="formula-box">
    Dice Score = ( 2 × |A ∩ B| ) / ( |A| + |B| ) &nbsp;&nbsp;&nbsp;|&nbsp;&nbsp;&nbsp; IoU (Jaccard) = |A ∩ B| / |A ∪ B|
</div>

<h2>HỌC PHẦN 6: THUẬT TOÁN LÀM NHẸ, NÉN MÔ HÌNH & GÓC NHÌN TỔNG QUÁT THIẾT BỊ BIÊN</h2>

<h3>1. Làm nhẹ ngay từ kiến trúc: Tích chập tách chiều (Depthwise Separable Convolution)</h3>
<ul>
    <li>Mạng <code>Standard 2D U-Net</code> gốc có tới <strong>31.04 triệu tham số (~118.37 MB)</strong> vì phép tích chập thường phải nhân xuyên qua mọi kênh cùng lúc.</li>
    <li>Nhóm thay bằng <strong>Tích chập tách chiều</strong> (tách thành 2 bước nhẹ: <em>Depthwise lọc không gian 3×3 từng kênh</em> + <em>Pointwise 1×1 trộn kênh</em>). Kết quả: Mô hình đề xuất <code>LightweightMultiTaskUNet2D</code> giảm xuống chỉ còn <strong>0.99 triệu tham số (3.76 MB)</strong> — giảm <strong>96.8% tham số</strong> và chạy nhanh gấp <strong>13.1 lần</strong>!</li>
</ul>

<h3>2. Thuật toán Nén mô hình (Quantization) & Bài toán tìm "Điểm vàng" (Sweet Spot)</h3>
<ul>
    <li><strong>Bản chất của Nén Lượng tử hóa (Quantization):</strong> Quy đổi các con số thập phân dài 32-bit (<code>FP32</code>) trong từ điển <code>state_dict</code> về dạng số 16-bit (<code>FP16</code>) hoặc số nguyên 8-bit (<code>INT8</code>), giúp dung lượng giảm tiếp từ <code>3.76 MB</code> xuống chỉ còn <strong>1.03 MB</strong>.</li>
    <li><strong>Tại sao nén quá tay lại mất Feature và giảm độ chính xác?</strong> Khi làm tròn hoặc gộp các con số tham số quá mạnh, các đặc trưng tinh vi (như viền mờ của khối u nhỏ) bị xóa nhòa. Nhiệm vụ thực nghiệm của nhóm Thuật toán là đo đạc và tìm ra <strong>"Điểm vàng" (Sweet Spot)</strong>: Dung lượng giảm cực mạnh (>90%) nhưng độ chính xác chỉ giảm rất nhẹ (1% – 3%), vẫn giữ vững mục tiêu <strong>Accuracy > 90%</strong> và <strong>Dice > 80%</strong>.</li>
</ul>

<h3>3. Góc nhìn Tổng quát về Thiết bị Biên (Dành cho thành viên Thuật toán nắm bức tranh chung)</h3>
<ul>
    <li><strong>Đóng gói đầu ra của nhóm Thuật toán:</strong> Nhóm Thuật toán chỉ cần huấn luyện và nén mô hình tối ưu xuất ra <strong>01 file chuẩn <code>.onnx</code></strong>.</li>
    <li><strong>Chạy trực tiếp trên Thiết bị biên (On-device Inference):</strong> File <code>.onnx</code> đó được nạp thẳng vào phần mềm trên máy tính CPU cấu hình thấp tại phòng khám (hoặc mạch nhúng biên). Khi bác sĩ nạp ảnh MRI thực tế vào, thiết bị biên tự tính toán trong <strong>~36 mili-giây</strong> và hiển thị kết quả khoanh vùng + bản đồ nhiệt <strong>Grad-CAM</strong> ngay tại chỗ mà không cần Internet.</li>
    <li><strong>Khái niệm Học liên kết (Federated Learning — Hướng mở rộng nếu kịp):</strong> Nếu đặt thiết bị biên tại nhiều bệnh viện (Viện A, B, C), để bảo mật bệnh án, các viện <strong>không gửi ảnh MRI bệnh nhân lên Server</strong> mà chỉ gửi <strong>từ điển tham số <code>state_dict</code></strong> về máy chủ <code>Aggregator</code> để tính trung bình cộng có trọng số (<code>FedAvg</code>) rồi cập nhật lại mô hình chung.</li>
</ul>

<h2>BẢNG TÓM TẮT "6 CÂU HỎI BẢN CHẤT" ĐỂ TỰ ÔN TẬP TRƯỚC KHI HỌP / BẢO VỆ</h2>

<table>
    <thead>
        <tr>
            <th style="width: 32%;">Câu hỏi của Thầy / Hội đồng</th>
            <th style="width: 68%;">Câu trả lời chuẩn bản chất (Ngắn gọn, dễ nhớ)</th>
        </tr>
    </thead>
    <tbody>
        <tr>
            <td><strong>1. "Model" sinh ra sau khi train thực chất là cái gì?</strong></td>
            <td>Thực chất là một <strong>bộ từ điển chứa các con số tham số/trọng số (<code>state_dict</code>)</strong> đã được tối ưu qua dữ liệu, gắn với công thức toán học của mạng CNN/U-Net.</td>
        </tr>
        <tr>
            <td><strong>2. "Feature" trong nhận diện ảnh u não là gì?</strong></td>
            <td>Là <strong>Đặc trưng hình ảnh</strong> (như cạnh sáng tối, hình dạng tròn/méo, kết cấu và vị trí khối u) được rút trích khi nhân ảnh MRI với bộ tham số của mô hình.</td>
        </tr>
        <tr>
            <td><strong>3. Sự khác nhau giữa CNN và U-Net là gì?</strong></td>
            <td><strong>CNN</strong> thu nhỏ ảnh dần để đưa ra nhãn <strong>Phân loại</strong> cho cả bức ảnh. <strong>U-Net</strong> có nhánh trái thu nhỏ (như CNN) và nhánh phải giải tích chập phóng to lại kèm đường nối tắt (<em>Skip Connections</em>) để <strong>Khoanh vùng từng pixel</strong> của khối u.</td>
        </tr>
        <tr>
            <td><strong>4. "Nén mô hình" là làm gì? Tại sao phải tìm "Điểm vàng"?</strong></td>
            <td>Là giảm số tham số (Tích chập tách chiều) và làm tròn độ chính xác con số trong <code>state_dict</code> (Quantization <code>FP32 → FP16/INT8</code>). Phải tìm <strong>Điểm vàng</strong> để dung lượng giảm mạnh (3–10 lần) mà không làm mất đi các <em>features</em> quan trọng.</td>
        </tr>
        <tr>
            <td><strong>5. "Data Bias" trên bộ dữ liệu công khai là gì?</strong></td>
            <td>Là hiện tượng mô hình chỉ quen với độ sáng/độ nét của máy chụp trong bộ dữ liệu mẫu. Nhóm khắc phục bằng cân bằng sáng cục bộ <strong>CLAHE</strong> và <strong>Augmentation</strong>.</td>
        </tr>
        <tr>
            <td><strong>6. Thiết bị biên hoạt động thế nào? Nếu có Federated Learning thì gửi gì đi?</strong></td>
            <td>Thiết bị biên nạp trực tiếp file <code>.onnx</code> để tự chẩn đoán ảnh tại chỗ. Nếu dùng <em>Federated Learning</em>, thiết bị biên chỉ gửi <strong>từ điển tham số <code>state_dict</code></strong> về máy chủ cộng trung bình (<code>FedAvg</code>), tuyệt đối không gửi ảnh bệnh nhân.</td>
        </tr>
    </tbody>
</table>

</body>
</html>
"""


def main():
    root_dir = Path(__file__).resolve().parent.parent
    html_temp = root_dir / "outputs" / "temp_core_guide.html"
    pdf_desktop = Path("C:/Users/DELL/Desktop/Cam_nang_Kien_thuc_Thuat_toan_Cot_loi_NCKH.pdf")
    pdf_outputs = root_dir / "outputs" / "Cam_nang_Kien_thuc_Thuat_toan_Cot_loi_NCKH.pdf"

    html_temp.parent.mkdir(parents=True, exist_ok=True)
    html_temp.write_text(HTML_CONTENT, encoding="utf-8")

    edge_paths = [
        Path("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"),
        Path("C:/Program Files/Microsoft/Edge/Application/msedge.exe"),
    ]
    edge_exe = next((p for p in edge_paths if p.exists()), None)
    if edge_exe is None:
        raise FileNotFoundError("Không tìm thấy Microsoft Edge để xuất PDF.")

    cmd = [
        str(edge_exe),
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={pdf_desktop}",
        html_temp.resolve().as_uri(),
    ]
    subprocess.run(cmd, check=True)

    if pdf_desktop.exists():
        shutil.copy2(pdf_desktop, pdf_outputs)
    if html_temp.exists():
        html_temp.unlink()

    print(f"PDF_CREATED: {pdf_desktop} ({pdf_desktop.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
