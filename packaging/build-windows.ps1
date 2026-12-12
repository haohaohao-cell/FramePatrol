$ErrorActionPreference = 'Stop'
$project = Split-Path -Parent $PSScriptRoot
$buildRoot = Join-Path $project ('build\windows\' + [guid]::NewGuid().ToString('N'))
$dist = Join-Path $project 'dist'
$package = Join-Path $buildRoot 'FramePatrol'
$archive = Join-Path $dist 'FramePatrol-Windows-x64.zip'

Push-Location -LiteralPath $project
try {
    New-Item -ItemType Directory -Path $buildRoot, $dist -Force | Out-Null
    $buildArgs = @(
        '--noconfirm', '--onedir', '--windowed', '--name', 'FramePatrol',
        '--distpath', $buildRoot, '--workpath', (Join-Path $buildRoot 'work'), '--specpath', $buildRoot,
        '--paths', $project,
        '--add-data', "${project}/zhunxun/resources:zhunxun/resources",
        '--add-data', "${project}/zhunxun/data/samples:zhunxun/data/samples",
        'packaging/windows_entry.py'
    )
    uv run --no-project --python 3.12 --with-requirements requirements.txt pyinstaller @buildArgs
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller exited with code $LASTEXITCODE" }

    # Build the archive before running the app so it contains no user database or footage.
    uv run --no-project --python 3.12 python -m zipfile -c $archive $package
    if ($LASTEXITCODE -ne 0) { throw "ZIP creation exited with code $LASTEXITCODE" }
    Get-Item -LiteralPath $archive
} finally {
    Pop-Location
}
