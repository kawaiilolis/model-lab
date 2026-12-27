<#
  Them/go "Analyze with Model Lab" vao menu chuot phai cua Explorer cho file .safetensors.
  Chi ghi HKCU (user hien tai) — khong can quyen admin, khong dong ton he thong.

  Cai:   powershell -ExecutionPolicy Bypass -File install_context_menu.ps1
  Go:    powershell -ExecutionPolicy Bypass -File install_context_menu.ps1 -Uninstall
#>
param([switch]$Uninstall)

$ErrorActionPreference = 'Stop'
$appDir = $PSScriptRoot
$vbs = Join-Path $appDir 'send_to_lab.vbs'
$verbKey = 'HKCU:\Software\Classes\SystemFileAssociations\.safetensors\shell\ModelLabAnalyze'

if ($Uninstall) {
    if (Test-Path $verbKey) { Remove-Item $verbKey -Recurse -Force }
    Write-Host 'Da go "Analyze with Model Lab" khoi menu chuot phai.'
    exit
}

if (-not (Test-Path $vbs)) { throw "Thieu file: $vbs" }

New-Item -Path $verbKey -Force | Out-Null
Set-ItemProperty -Path $verbKey -Name '(Default)' -Value 'Analyze with Model Lab'

$cmdKey = Join-Path $verbKey 'command'
New-Item -Path $cmdKey -Force | Out-Null
Set-ItemProperty -Path $cmdKey -Name '(Default)' -Value "wscript.exe `"$vbs`" `"%1`""

Write-Host 'Da them "Analyze with Model Lab" vao menu chuot phai cho file .safetensors.'
Write-Host 'Go bang: powershell -ExecutionPolicy Bypass -File install_context_menu.ps1 -Uninstall'
