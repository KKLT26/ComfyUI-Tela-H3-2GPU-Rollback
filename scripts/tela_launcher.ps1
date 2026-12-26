<#
.SYNOPSIS
  Self-contained zero-CLI launcher for Dual-GPU Zero-NCCL `tela.exe` (ComfyUI Bridge / p2p-bench / CLI render).
  Double-click `双击启动_双卡Tela.bat` to run.
#>
$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$rootDir = Split-Path -Parent $scriptDir
$configPath = Join-Path $scriptDir "tela_user_config.json"

function Clean-PathInput([string]$raw) {
    if (-not $raw) { return "" }
    return $raw.Trim().Trim('"').Trim("'")
}

function Ensure-CudaPath {
    $extra = @()
    if ($env:CUDA_BIN_DIR -and (Test-Path $env:CUDA_BIN_DIR)) {
        $extra += $env:CUDA_BIN_DIR
    }
    if ($env:CUDA_PATH) {
        foreach ($sub in @("bin\x64", "bin")) {
            $cand = Join-Path $env:CUDA_PATH $sub
            if (Test-Path $cand) { $extra += $cand }
        }
    }
    $cudaRoot = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA"
    if (Test-Path $cudaRoot) {
        $vers = Get-ChildItem -Path $cudaRoot -Directory | Sort-Object Name -Descending
        foreach ($v in $vers) {
            foreach ($sub in @("bin\x64", "bin")) {
                $cand = Join-Path $v.FullName $sub
                if (Test-Path $cand) { $extra += $cand }
            }
        }
    }
    if ($extra.Count -gt 0) {
        $env:PATH = ($extra -join ";") + ";" + $env:PATH
    }
}

function Test-WindowsRuntimeDlls([string]$exePath) {
    $dirs = @()
    if ($exePath -and (Test-Path $exePath)) {
        $dirs += (Split-Path -Parent $exePath)
    }
    $dirs += ($env:PATH -split ';' | Where-Object { $_ -and (Test-Path $_) })
    $dirs += (Join-Path $env:SystemRoot "System32")
    $required = @("cublasLt64_13.dll", "MSVCP140.dll", "MSVCP140_ATOMIC_WAIT.dll", "VCRUNTIME140.dll", "VCRUNTIME140_1.dll")
    $missing = @()
    foreach ($dll in $required) {
        $found = $false
        foreach ($d in $dirs) {
            if (Test-Path (Join-Path $d $dll)) { $found = $true; break }
        }
        if (-not $found) { $missing += $dll }
    }
    if ($missing.Count -gt 0) {
        Write-Host ""
        Write-Host "[运行库检查警告] 未在 PATH 中找到以下预编译依赖 DLL: $($missing -join ', ')" -ForegroundColor Red
        if ($missing -contains "cublasLt64_13.dll") {
            Write-Host "  -> 需要 CUDA 13 运行库（PyTorch cu130+ 的 torch\lib、pip 包 nvidia-cublas，或安装 NVIDIA CUDA Toolkit 13.x）" -ForegroundColor Yellow
            Write-Host "  -> 如已装在 ComfyUI 的 torch\lib 下，可设置环境变量 CUDA_BIN_DIR 指向该目录后重试。" -ForegroundColor Yellow
        }
        if (($missing -contains "MSVCP140.dll") -or ($missing -contains "VCRUNTIME140.dll")) {
            Write-Host "  -> 需要安装 Microsoft Visual C++ 2015-2022 Redistributable (x64)。" -ForegroundColor Yellow
        }
        Write-Host ""
    }
}

function Detect-Gpus {
    try {
        $lines = & nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader 2>$null
        if ($LASTEXITCODE -eq 0 -and $lines) {
            return @($lines | Where-Object { $_.Trim() -ne "" })
        }
    } catch {}
    return @()
}

function Find-Binary([string]$name) {
    foreach ($c in @(
        (Join-Path $scriptDir $name),
        (Join-Path $rootDir $name),
        (Join-Path $rootDir "bin\$name"),
        (Join-Path $rootDir "comfyui-bridge\ComfyUI-Tela-H3-Bridge\bin\$name"),
        (Join-Path (Split-Path -Parent $rootDir) "01_放入ComfyUI_custom_nodes\ComfyUI-Tela-H3-Bridge\bin\$name"),
        (Join-Path $rootDir "build\$name"),
        (Join-Path $rootDir "build_sm75\$name")
    )) {
        if (Test-Path $c) { return (Resolve-Path $c).Path }
    }
    return ""
}

Ensure-CudaPath

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "   MiniMax H3 零 NCCL 双卡 Tela — 小白一键启动器" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host ""

$gpus = Detect-Gpus
$gpuCount = $gpus.Count
if ($gpuCount -gt 0) {
    Write-Host "[显卡检测] 检测到 $gpuCount 张 NVIDIA 显卡：" -ForegroundColor Green
    foreach ($g in $gpus) { Write-Host "  - $g" }
} else {
    Write-Host "[提示] 未检测到 nvidia-smi，稍后可手动确认单卡/双卡模式。" -ForegroundColor Yellow
}
Write-Host ""

if ($gpuCount -eq 1) {
    Write-Host "[温馨提示] 当前仅检测到 1 张显卡；v0.5.0 已默认开启 FP32 精确折叠 + .telafold 缓存，可直接配合 ComfyUI 节点托管启动，无需单独开本窗口。" -ForegroundColor Yellow
    Write-Host ""
}

Write-Host "请选择操作：" -ForegroundColor Yellow
Write-Host "  [1] 启动 ComfyUI 双卡加速后端 (tela serve --preload-codecs off，搭配 ComfyUI-Tela-H3-Bridge)"
Write-Host "  [2] 双卡硬件诊断 + A/B 测速报告 (p2p-bench.exe --diag --markdown，约 10 秒)"
Write-Host "  [3] 直接命令行渲染一条测试视频 (tela render --tp-devices 0,1)"
$action = (Read-Host "输入 1 / 2 / 3（回车默认 1）").Trim()
if ($action -eq "") { $action = "1" }

if ($action -eq "2") {
    $benchExe = Find-Binary "p2p-bench.exe"
    while (-not (Test-Path $benchExe)) {
        $benchExe = Clean-PathInput (Read-Host "请把 p2p-bench.exe 拖进本窗口后回车")
    }
    Write-Host "[运行] $benchExe --diag --markdown" -ForegroundColor Green
    Test-WindowsRuntimeDlls $benchExe
    & $benchExe --diag --markdown
    exit $LASTEXITCODE
}

$cfg = $null
if (Test-Path $configPath) {
    try {
        $cfg = Get-Content -Raw -Encoding UTF8 $configPath | ConvertFrom-Json
        Write-Host ""
        Write-Host "[已读取上次配置]" -ForegroundColor Cyan
        Write-Host "  tela.exe : $($cfg.TelaExe)"
        Write-Host "  模型目录 : $($cfg.ModelsDir)"
        Write-Host "  底模     : $($cfg.Checkpoint)"
        Write-Host "  LoRA     : $(if ($cfg.Lora) { $cfg.Lora } else { '(无)' })"
        Write-Host "  并行模式 : $(if ($cfg.Emulate2) { '单卡模拟双卡 (--tp-emulate 2)' } elseif ($cfg.TpDevices) { "双卡 TP (--tp-devices $($cfg.TpDevices))" } else { '单卡' })"
        Write-Host "  注意力   : $(if ($cfg.Spark) { 'Spark 稀疏加速 (推荐)' } else { '无损 Dense (mma_int8)' })"
        $reuse = (Read-Host "直接按 [回车] 沿用上次配置，输入 r 回车重新选择").Trim().ToLower()
        if ($reuse -eq "r") { $cfg = $null }
    } catch { $cfg = $null }
}

if (-not $cfg) {
    $telaExe = Find-Binary "tela.exe"
    while (-not (Test-Path $telaExe)) {
        Write-Host ""
        $telaExe = Clean-PathInput (Read-Host "[1/4] 请把 tela.exe 拖进本窗口后回车")
    }

    $modelsDir = ""
    while (-not (Test-Path $modelsDir)) {
        Write-Host ""
        $modelsDir = Clean-PathInput (Read-Host "[2/4] 请把你的 ComfyUI\models 文件夹拖进本窗口后回车")
    }

    $diffDir = Join-Path $modelsDir "diffusion_models"
    $diffFiles = @()
    if (Test-Path $diffDir) {
        $diffFiles = @(Get-ChildItem -Path $diffDir -Filter "*.safetensors" -File | Sort-Object Name)
    }
    $checkpoint = ""
    if ($diffFiles.Count -gt 0) {
        Write-Host ""
        Write-Host "[3/4] 选择 MiniMax H3 主模型（输入编号回车）：" -ForegroundColor Yellow
        for ($i = 0; $i -lt $diffFiles.Count; $i++) {
            $gb = [math]::Round($diffFiles[$i].Length / 1GB, 2)
            Write-Host ("  [{0}] {1} ({2} GB)" -f ($i + 1), $diffFiles[$i].Name, $gb)
        }
        while ($checkpoint -eq "") {
            $pick = (Read-Host "输入编号 (1-$($diffFiles.Count))").Trim()
            if ($pick -match '^\d+$') {
                $idx = [int]$pick - 1
                if ($idx -ge 0 -and $idx -lt $diffFiles.Count) { $checkpoint = $diffFiles[$idx].Name }
            }
        }
    } else {
        $checkpoint = (Read-Host "[3/4] 请手动输入主模型文件名").Trim()
    }

    $tpDevices = ""
    $emulate2 = $false
    if ($gpuCount -ge 2) {
        $ans = (Read-Host "检测到多卡，开启双卡张量并行 0,1？[回车=开启 / n=单卡]").Trim().ToLower()
        if ($ans -ne "n") { $tpDevices = "0,1" }
    } else {
        $ans = (Read-Host "当前单卡：是否用 --tp-emulate 2 模拟双卡验证？[y=开启 / 回车=普通单卡]").Trim().ToLower()
        if ($ans -eq "y") { $emulate2 = $true }
    }

    $loraSpec = ""
    $loraDir = Join-Path $modelsDir "loras"
    $loraFiles = @()
    if (Test-Path $loraDir) {
        $loraFiles = @(Get-ChildItem -Path $loraDir -Filter "*.safetensors" -File | Sort-Object Name)
    }
    if ($loraFiles.Count -gt 0) {
        Write-Host ""
        Write-Host "[4/4] 是否挂载加速 LoRA？（融合底模直接回车跳过）" -ForegroundColor Yellow
        Write-Host "  [0] 跳过"
        for ($i = 0; $i -lt $loraFiles.Count; $i++) {
            Write-Host ("  [{0}] {1}" -f ($i + 1), $loraFiles[$i].Name)
        }
        $lpick = (Read-Host "输入编号（回车跳过）").Trim()
        if ($lpick -match '^\d+$' -and [int]$lpick -ge 1 -and [int]$lpick -le $loraFiles.Count) {
            $loraName = $loraFiles[[int]$lpick - 1].Name
            $strength = (Read-Host "强度（回车默认 0.75）").Trim()
            if ($strength -eq "") { $strength = "0.75" }
            $defMode = if ($tpDevices -ne "") { "branch" } else { "fold" }
            $mode = (Read-Host "模式 [branch=BF16旁路(双卡默认) / fold=INT8折叠(单卡默认)]，回车默认 $defMode").Trim().ToLower()
            if ($mode -ne "branch" -and $mode -ne "fold") { $mode = $defMode }
            $loraSpec = "${loraName}:${strength}:${mode}"
        }
    }

    $spAns = (Read-Host "注意力模式 [1=Spark 稀疏加速(推荐) / 2=无损 Dense]，回车默认 1").Trim()
    $useSpark = ($spAns -ne "2")

    $cfg = [PSCustomObject]@{
        TelaExe    = $telaExe
        ModelsDir  = $modelsDir
        Checkpoint = $checkpoint
        Lora       = $loraSpec
        TpDevices  = $tpDevices
        Emulate2   = $emulate2
        Spark      = $useSpark
        Listen     = "127.0.0.1:8765"
    }
    $cfg | ConvertTo-Json -Depth 4 | Set-Content -Path $configPath -Encoding UTF8
}

$argsList = @()
$parkJob = $null
if ($action -eq "1") {
    $listen = if ($cfg.Listen) { $cfg.Listen } else { "127.0.0.1:8765" }
    $argsList += @("serve", "--listen", $listen, "--preload-codecs", "off")
    # Park VRAM once ready so ComfyUI's Qwen3-VL loads with full GPU 0 VRAM on first prompt
    $baseUrl = "http://$listen"
    $parkJob = Start-Job -ScriptBlock {
        param($url)
        for ($i = 0; $i -lt 300; $i++) {
            Start-Sleep -Milliseconds 500
            try {
                $h = Invoke-RestMethod -Uri "$url/health" -TimeoutSec 2
                if ($h.ready -eq $true) {
                    $f = Invoke-RestMethod -Uri "$url/free" -Method Post -TimeoutSec 10
                    Write-Output "[tela_launcher] Ready -> VRAM parked (free=$($f.vram_free_mb)/$($f.vram_total_mb) MiB). You can queue ComfyUI now!"
                    break
                }
            } catch {}
        }
    } -ArgumentList $baseUrl
} else {
    $prompt = (Read-Host "请输入英文提示词（回车使用默认雨夜电车示例）").Trim()
    if ($prompt -eq "") {
        $prompt = "Cinematic medium tracking shot of a red tram gliding through a rain-washed cobblestone street at dusk, warm golden streetlamps reflecting on wet pavement, natural 35mm film grain."
    }
    $outMp4 = Join-Path $rootDir "out_tp2_test.mp4"
    $argsList += @(
        "render",
        "--width", "1184", "--height", "672", "--frames", "73", "--steps", "8", "--seed", "42",
        "--prompt", $prompt, "--out", $outMp4
    )
}

$argsList += @("--models", $cfg.ModelsDir, "--checkpoint", $cfg.Checkpoint)
if ($cfg.Lora) { $argsList += @("--lora", $cfg.Lora) }
if ($cfg.Emulate2) {
    $argsList += @("--tp-emulate", "2")
} elseif ($cfg.TpDevices) {
    $argsList += @("--tp-devices", $cfg.TpDevices)
}
if ($env:TELA_TP_HOST_BOUNCE -and ($env:TELA_TP_HOST_BOUNCE.Trim().ToLower() -in @("1", "true", "on", "yes"))) {
    $argsList += @("--tp-host-bounce", "on")
}
if ($env:TELA_TP_TRANSPORT -and $env:TELA_TP_TRANSPORT.Trim()) {
    $argsList += @("--tp-transport", $env:TELA_TP_TRANSPORT.Trim())
}
if ($env:TELA_TP_CHUNK_MB -and $env:TELA_TP_CHUNK_MB.Trim()) {
    $argsList += @("--tp-chunk-mb", $env:TELA_TP_CHUNK_MB.Trim())
}
if ($cfg.Spark) {
    $argsList += @("--spark", "on")
} else {
    $argsList += @("--spark", "off")
}

# Enable FP32 INT8 Fold by default unless caller explicitly overrides it
if (-not $env:TELA_H3_INT8_FOLD_FP32) {
    $env:TELA_H3_INT8_FOLD_FP32 = "1"
}

# Protect <=72 GiB hosts from dual-process RAM paging alongside ComfyUI Qwen3-VL
if ($action -eq "1") {
    $envRam = "$env:TELA_RAM_BUDGET".Trim()
    $envSpill = "$env:TELA_SPILL_DIR".Trim().Trim('"')
    $ramLow = $envRam.ToLowerInvariant()
    if ($ramLow -notin @("off", "none", "0")) {
        if ($ramLow -eq "auto") {
            $envRam = ""
        }
        $spillDir = if ($envSpill) { $envSpill } else { Join-Path $rootDir "tela_spill" }
        if ($envRam) {
            New-Item -ItemType Directory -Force -Path $spillDir | Out-Null
            $argsList += @("--ram-budget", $envRam, "--spill-dir", $spillDir)
        } else {
            try {
                $totalRamGiB = (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB
                if ($totalRamGiB -gt 0 -and $totalRamGiB -le 72) {
                    New-Item -ItemType Directory -Force -Path $spillDir | Out-Null
                    $driveRoot = [System.IO.Path]::GetPathRoot((Resolve-Path $spillDir).Path)
                    $freeGiB = ([System.IO.DriveInfo]::new($driveRoot)).AvailableFreeSpace / 1GB
                    if ($freeGiB -ge 24) {
                        $autoBudget = if ($totalRamGiB -ge 48) { "12gb" } else { "4gb" }
                        $argsList += @("--ram-budget", $autoBudget, "--spill-dir", $spillDir)
                    }
                }
            } catch {}
        }
    }
}

Test-WindowsRuntimeDlls $cfg.TelaExe
Write-Host ""
Write-Host "[启动] $($cfg.TelaExe) $($argsList -join ' ')" -ForegroundColor Green
try {
    & $cfg.TelaExe @argsList
} finally {
    if ($parkJob) {
        Receive-Job -Job $parkJob -ErrorAction SilentlyContinue
        Remove-Job -Job $parkJob -Force -ErrorAction SilentlyContinue
    }
}
