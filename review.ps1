$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    $envRoot = (Resolve-Path '..\..\insurance-cltv\.venv').Path
    $python = Join-Path $envRoot 'python.exe'
    $env:PATH = "$envRoot\Library\bin;$envRoot;$env:PATH"
}
& $python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8541 --browser.gatherUsageStats false
