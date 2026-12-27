$ErrorActionPreference = "Stop"

# Identify the project directory.
$ProjectRoot = $PSScriptRoot
$VenvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

Write-Host "`n=== Football AI Setup ===" -ForegroundColor Cyan

# Check that Python is available.
Write-Host "`n[1/4] Checking Python..."
py -3.14 --version
if ($LASTEXITCODE -ne 0) {
    throw "Python 3.14 was not found."
}

# Create the virtual environment if necessary.
Write-Host "`n[2/4] Checking virtual environment..."
if (-not (Test-Path $VenvPython)) {
    Write-Host "Creating .venv..."
    py -3.14 -m venv (Join-Path $ProjectRoot ".venv")
}

# Install project dependencies.
Write-Host "`n[3/4] Installing dependencies..."
& $VenvPython -m pip install -r (Join-Path $ProjectRoot "requirements.txt")
if ($LASTEXITCODE -ne 0) {
    throw "Dependency installation failed."
}

# Verify OpenCV.
Write-Host "`n[4/4] Verifying OpenCV..."
& $VenvPython -c "import cv2; print('OpenCV version:', cv2.__version__)"
if ($LASTEXITCODE -ne 0) {
    throw "OpenCV verification failed."
}

# Open the project in VS Code.
Write-Host "`nOpening Football AI in VS Code..."
if (Get-Command code -ErrorAction SilentlyContinue) {
    code $ProjectRoot
} else {
    Write-Warning "VS Code command 'code' was not found. Open the project manually."
}

Write-Host "`nSetup completed successfully!" -ForegroundColor Green
