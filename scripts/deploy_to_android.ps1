<#
.SYNOPSIS
    Đẩy trọn bộ Dual-Mode Edge AI (code zero-PyTorch + model .onnx + ảnh MRI mẫu .mat/.png)
    sang điện thoại Android (ví dụ Redmi Note 8) qua ADB vào /sdcard/BrainTumorEdge.
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\deploy_to_android.ps1
    powershell -ExecutionPolicy Bypass -File scripts\deploy_to_android.ps1 -IncludeHeavy
#>
param(
    [switch]$IncludeHeavy,
    [string]$RemoteDir = "/sdcard/BrainTumorEdge"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot

# 1. Tìm adb.exe
$Adb = (Get-Command adb -ErrorAction SilentlyContinue).Source
if (-not $Adb) {
    $candidates = @(
        "D:\content\gym_autopilot\tools\platform-tools\adb.exe",
        "$env:LOCALAPPDATA\Android\Sdk\platform-tools\adb.exe",
        "C:\platform-tools\adb.exe"
    )
    foreach ($c in $candidates) { if (Test-Path $c) { $Adb = $c; break } }
}
if (-not $Adb) { throw "Không tìm thấy adb.exe. Hãy cài Android platform-tools hoặc thêm vào PATH." }

Write-Host "[*] Sử dụng ADB: $Adb"
$devLines = (& $Adb devices) | Select-String "\tdevice$"
if (-not $devLines) { throw "Chưa thấy thiết bị Android nào ở trạng thái 'device'. Kiểm tra cáp USB & USB Debugging." }
$Serial = ($devLines[0].Line -split "\s+")[0]
Write-Host "[+] Thiết bị đích: $Serial"

# 2. Tạo cấu trúc thư mục trên điện thoại
& $Adb -s $Serial shell "mkdir -p $RemoteDir/edge $RemoteDir/src $RemoteDir/models $RemoteDir/samples"

# 3. Đẩy mã nguồn siêu nhẹ (zero PyTorch)
Write-Host "[*] Đang đẩy mã nguồn Edge & src/mri_io.py..."
& $Adb -s $Serial push "$RepoRoot\edge\__init__.py" "$RemoteDir/edge/" | Out-Null
& $Adb -s $Serial push "$RepoRoot\edge\edge_app.py" "$RemoteDir/edge/" | Out-Null
& $Adb -s $Serial push "$RepoRoot\edge\edge_benchmark.py" "$RemoteDir/edge/" | Out-Null
& $Adb -s $Serial push "$RepoRoot\edge\setup_termux_edge.sh" "$RemoteDir/edge/" | Out-Null
& $Adb -s $Serial push "$RepoRoot\src\__init__.py" "$RemoteDir/src/" | Out-Null
& $Adb -s $Serial push "$RepoRoot\src\config.py" "$RemoteDir/src/" | Out-Null
& $Adb -s $Serial push "$RepoRoot\src\mri_io.py" "$RemoteDir/src/" | Out-Null

# Chuyển line ending của setup_termux_edge.sh sang LF (tránh lỗi \r trên Linux/Termux)
& $Adb -s $Serial shell "tr -d '\r' < $RemoteDir/edge/setup_termux_edge.sh > $RemoteDir/edge/setup_termux_edge.sh.tmp && mv $RemoteDir/edge/setup_termux_edge.sh.tmp $RemoteDir/edge/setup_termux_edge.sh"

# 4. Đẩy các model ONNX
$ckptDir = Join-Path $RepoRoot "outputs\checkpoints"
$models = @(
    "mobilenetv2_unet_2d_fp32.onnx",
    "light_multitask_unet_2d_fp32.onnx",
    "light_multitask_unet_2d_int8.onnx",
    "mobilenet_v2_cls_fp32.onnx",
    "mobilenet_v2_cls_int8.onnx",
    "basic_cnn_cls_fp32.onnx"
)
if ($IncludeHeavy) { $models += "standard_unet_2d_fp32.onnx" }

foreach ($m in $models) {
    $p = Join-Path $ckptDir $m
    if (Test-Path $p) {
        Write-Host "  -> Pushing model: $m"
        & $Adb -s $Serial push $p "$RemoteDir/models/" | Out-Null
    }
}

# 5. Đẩy 4 ảnh MRI 2D mẫu (3 loại u .mat Figshare + 1 ca bình thường .png)
$matDir = Join-Path $RepoRoot "data\raw\figshare\mat_files"
$noTumorDir = Join-Path $RepoRoot "data\processed\classification\test\no_tumor"

$sampleMats = @("1.mat", "709.mat", "2135.mat")
foreach ($sm in $sampleMats) {
    $mp = Join-Path $matDir $sm
    if (Test-Path $mp) {
        Write-Host "  -> Pushing sample .mat: $sm"
        & $Adb -s $Serial push $mp "$RemoteDir/samples/" | Out-Null
    }
}
if (Test-Path $noTumorDir) {
    $nt = Get-ChildItem $noTumorDir -Filter "*.png" | Select-Object -First 1
    if ($nt) {
        Write-Host "  -> Pushing sample no_tumor: $($nt.Name)"
        & $Adb -s $Serial push $nt.FullName "$RemoteDir/samples/" | Out-Null
    }
}

Write-Host "`n[✓] ĐÃ ĐẨY XONG TOÀN BỘ GÓI EDGE SANG: $RemoteDir"
Write-Host "=== BƯỚC TIẾP THEO TRONG TERMUX TRÊN ĐIỆN THOẠI ==="
Write-Host "  1. Cấp quyền đọc bộ nhớ (chỉ 1 lần):  termux-setup-storage"
Write-Host "  2. Cài môi trường Debian ARM64 (1 lần): bash $RemoteDir/edge/setup_termux_edge.sh install"
Write-Host "  3. Chạy Dual-Mode Edge Server:         bash $RemoteDir/edge/setup_termux_edge.sh run"
Write-Host "  4. Chạy đo Benchmark ARM64 xuất CSV:   bash $RemoteDir/edge/setup_termux_edge.sh bench"
