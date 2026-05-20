# Downloads the 4 MNIST IDX files into data/ and gunzips them.
# Run from project root:
#     powershell -ExecutionPolicy Bypass -File .\scripts\download_mnist.ps1

$ErrorActionPreference = 'Stop'

$baseUrl = 'https://ossci-datasets.s3.amazonaws.com/mnist'
$files = @(
    'train-images-idx3-ubyte.gz',
    'train-labels-idx1-ubyte.gz',
    't10k-images-idx3-ubyte.gz',
    't10k-labels-idx1-ubyte.gz'
)

$dataDir = Join-Path $PSScriptRoot '..\data'
New-Item -ItemType Directory -Path $dataDir -Force | Out-Null

foreach ($f in $files) {
    $gzPath = Join-Path $dataDir $f
    $outPath = $gzPath -replace '\.gz$', ''

    if (Test-Path $outPath) {
        Write-Host "[skip] $f already extracted"
        continue
    }

    Write-Host "[get ] $baseUrl/$f"
    Invoke-WebRequest -Uri "$baseUrl/$f" -OutFile $gzPath -UseBasicParsing

    Write-Host "[gunzip] $f"
    $inStream = [System.IO.File]::OpenRead($gzPath)
    $gzStream = New-Object System.IO.Compression.GZipStream(
        $inStream, [System.IO.Compression.CompressionMode]::Decompress)
    $outStream = [System.IO.File]::Create($outPath)
    $gzStream.CopyTo($outStream)
    $outStream.Close(); $gzStream.Close(); $inStream.Close()
    Remove-Item $gzPath
}

Write-Host "done. files in $dataDir"
Get-ChildItem $dataDir | Select-Object Name, Length
