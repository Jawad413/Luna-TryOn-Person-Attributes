param([string]$SourceRoot = 'C:\translator_app')
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$files = @{
    'Person_Color_Detection\selfie_multiclass_256x256.tflite' = 'models\selfie_multiclass_256x256.tflite'
    'models\gender\face-detection-retail-0004.xml' = 'models\gender\face-detection-retail-0004.xml'
    'models\gender\face-detection-retail-0004.bin' = 'models\gender\face-detection-retail-0004.bin'
    'models\gender\age-gender-recognition-retail-0013.xml' = 'models\gender\age-gender-recognition-retail-0013.xml'
    'models\gender\age-gender-recognition-retail-0013.bin' = 'models\gender\age-gender-recognition-retail-0013.bin'
    'models\clothes\config.json' = 'models\clothes\config.json'
    'models\clothes\preprocessor_config.json' = 'models\clothes\preprocessor_config.json'
    'models\clothes\model.safetensors' = 'models\clothes\model.safetensors'
}
foreach ($rel in $files.Keys) {
    $src = Join-Path $SourceRoot $rel
    if (-not (Test-Path -LiteralPath $src -PathType Leaf)) { throw "Missing model: $src" }
}
foreach ($rel in $files.Keys) {
    $src = Join-Path $SourceRoot $rel
    $dst = Join-Path $root $files[$rel]
    New-Item -ItemType Directory -Force -Path (Split-Path $dst) | Out-Null
    if (Test-Path -LiteralPath $dst) {
        if ((Get-FileHash $src).Hash -ne (Get-FileHash $dst).Hash) { throw "Different file already exists: $dst" }
    } else { Copy-Item -LiteralPath $src -Destination $dst }
    Write-Host "Ready: $dst"
}
