$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
$engine = Join-Path $repo 'ai'
if (!(Test-Path (Join-Path $engine 'src/aroe'))) { $engine = $repo }
if (!(Test-Path (Join-Path $repo 'frontend/out/index.html'))) {
    throw 'Build the console from frontend/ with npm install and npm run build first.'
}
$env:AROE_CONFIG = Join-Path $engine 'aroe.toml'
$env:PYTHONPATH = (Join-Path $engine 'src') + [IO.Path]::PathSeparator + $repo
if (!$env:AROE_ENGINE_TOKEN) { $env:AROE_ENGINE_TOKEN = [guid]::NewGuid().ToString('N') }
Push-Location $repo
try { python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000 }
finally { Pop-Location }

