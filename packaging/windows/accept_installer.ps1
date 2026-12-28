# Only run on a fresh GitHub-hosted Windows runner.
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
if ($env:RUNNER_ENVIRONMENT -ne 'github-hosted' -or $env:RUNNER_ARCH -ne 'X64') { throw 'Hosted x64 required' }
$review=$PSScriptRoot
$pins=Get-Content "$review\candidate.json" -Raw | ConvertFrom-Json
$setup=Join-Path $review $pins.file
if ((Get-FileHash $setup).Hash -ne $pins.sha256 -or (Get-Item $setup).Length -ne $pins.bytes) { throw 'Unexpected installer' }
$env:PATH="$env:SystemRoot\System32;$env:SystemRoot;$env:SystemRoot\System32\WindowsPowerShell\v1.0"
$env:PYTHONHOME=$null
$env:PYTHONPATH=$null
$env:SSL_CERT_FILE=$null
$env:PYTHONUTF8='1'
$env:PYTHONSAFEPATH='1'
function Record-Step([string]$label) { Write-Output "Passed $label" }
$target='C:\ReviewApp'
$data=Join-Path $env:APPDATA 'sorta'
$base=Join-Path $env:LOCALAPPDATA '.local\SortaAcceptance'
$menu=Join-Path ([Environment]::GetFolderPath('Programs')) 'Sorta'
if(!$env:LOCALAPPDATA -or (Test-Path $target) -or (Test-Path $data) -or (Test-Path $menu) -or (Test-Path $base)){throw 'Requires clean profile'}
if($env:PYTHONOPTIMIZE){throw 'Optimized Python is not an acceptance environment'}
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONNOUSERSITE='1'
$env:HF_HUB_OFFLINE='1'
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
New-Item -ItemType Directory -Path "$base\empty" |Out-Null
Set-Location $base
& powershell.exe -NoProfile -File "$review\verify_install.ps1" -InstallDir "$base\empty" -WorkDir "$base\empty" *> $null
if($LASTEXITCODE -ne 1){throw 'Negative control failed'}
Record-Step 'negative'
$proc=Start-Process -Wait -WindowStyle Hidden -FilePath $setup -PassThru -ArgumentList '/VERYSILENT','/CURRENTUSER','/NORESTART','/SUPPRESSMSGBOXES','/DIR=C:\ReviewApp'
if($proc.ExitCode -ne 0){throw 'Installation failed'}
foreach($file in 'Sorta.lnk','Sorta setup.lnk','Uninstall Sorta.lnk'){
 if(!(Test-Path -LiteralPath "$menu\$file")){throw 'Missing shortcut'}
}
if((Get-FileHash "$data\config.yaml").Hash -ne (Get-FileHash "$target\config.example.yaml").Hash){throw 'Configuration mismatch'}
Record-Step 'installed'
$python="$target\python\python.exe"
& $python -B -c "import sys; sys.exit(1 if sys.flags.optimize else 0)"
if($LASTEXITCODE){throw 'Python assertions are required'}
& $python -B "$review\installed_inventory.py" inspect
if($LASTEXITCODE){throw 'Installed payload mismatch'}
Record-Step 'integrity'
# A missing application dependency must fail even on a runner with Python installed.
$package=Join-Path $target 'lib\PIL'
$aside=Join-Path $base 'missing-PIL'
Move-Item -LiteralPath $package -Destination $aside
try {
 & $python -B -c "import importlib.util,sys;sys.exit(1 if importlib.util.find_spec('PIL') is None else 0)"
 if($LASTEXITCODE -ne 1){throw 'Global import masked missing Pillow'}
 & powershell.exe -NoProfile -File "$review\verify_install.ps1" -InstallDir $target -WorkDir $data *> $null
 if($LASTEXITCODE -eq 0){throw 'Missing dependency was accepted'}
} finally { Move-Item -LiteralPath $aside -Destination $package }
Record-Step 'missing dependency'
& powershell.exe -NoProfile -File "$review\verify_install.ps1" -InstallDir $target -WorkDir $data
if($LASTEXITCODE){throw 'Index or CLI failure'}
Record-Step 'cli'
& $python -B "$review\installed_media.py"
if($LASTEXITCODE){throw 'UI or collection export failed'}
Record-Step 'export'
& $python -B "$review\installed_inventory.py" exchange
if($LASTEXITCODE){throw 'GeoStack verification failed'}
$prior=(Get-FileHash "$data\config.yaml").Hash
Push-Location $data
try {
 if(!(Test-Path -LiteralPath "$data\sorta.db" -PathType Leaf)){throw 'Missing persistent index'}
 $stats=& $python -B -X utf8 -m sorta.cli stats 2>&1|Out-String
 if($LASTEXITCODE -or $stats -notmatch 'Files in the index:\s*14\b'){throw 'Restart could not read all indexed frames'}
 $repeat=& $python -B -X utf8 -m sorta.cli index "$data\verify-frames" 2>&1|Out-String
 if($LASTEXITCODE -or $repeat -notmatch '\+0 new' -or $repeat -notmatch '0 errors'){throw 'Repeated indexing changed membership'}
 $stats=& $python -B -X utf8 -m sorta.cli stats 2>&1|Out-String
 if($LASTEXITCODE -or $stats -notmatch 'Files in the index:\s*14\b'){throw 'Updated membership mismatch'}
} finally { Pop-Location }
if($LASTEXITCODE -or (Get-FileHash "$data\config.yaml").Hash -ne $prior){throw 'Restart changed settings'}
Record-Step 'import'
$items=Get-ChildItem -LiteralPath "$data\verify-frames","$base\integration" -File|Where-Object {$_.Extension -in '.jpg','.png'}|Get-FileHash
if($items.Count -lt 17){throw 'Missing original files'}
$conf=(Get-FileHash "$data\config.yaml").Hash
Set-Location $env:USERPROFILE
$proc=Start-Process -WindowStyle Hidden -Wait -PassThru -FilePath "$target\unins000.exe" -ArgumentList '/VERYSILENT','/NORESTART','/SUPPRESSMSGBOXES'
if($proc.ExitCode -ne 0 -or (Test-Path "$menu\Sorta.lnk") -or (Get-ChildItem -LiteralPath $target -Recurse -File -ErrorAction SilentlyContinue)){throw 'Uninstallation failed'}
if((Get-FileHash "$data\config.yaml").Hash -ne $conf){throw 'Configuration lost'}
foreach($item in $items){if((Get-FileHash -LiteralPath $item.Path).Hash -ne $item.Hash){throw 'Changed original'}}

Record-Step 'uninstall and retention'
