<#
.SYNOPSIS
    Creates branded Windows Desktop shortcuts for every Simulature standalone example
    under Desktop\CYBR Examples\01 Simulature\.
#>
[CmdletBinding()]
param(
    [string]$DesktopRoot = (Join-Path ([Environment]::GetFolderPath('Desktop')) 'CYBR Examples\01 Simulature')
)

$ErrorActionPreference = 'Stop'
$examplesDir = $PSScriptRoot
$repoRoot    = Split-Path -Parent $examplesDir
$pythonExe   = (Get-Command python -ErrorAction Stop).Source

$iconCandidate = Join-Path (Split-Path -Parent $repoRoot) 'shortcut-icons\simulature-forest.ico'
$iconLoc = if (Test-Path $iconCandidate) { "$iconCandidate,0" } else { "$env:SystemRoot\System32\SHELL32.dll,21" }

New-Item -ItemType Directory -Force -Path $DesktopRoot | Out-Null
$wsh = New-Object -ComObject WScript.Shell

function New-Shortcut {
    param(
        [string]$Name,
        [string]$Target,
        [string]$Arguments,
        [string]$WorkingDir,
        [string]$Description
    )
    $lnkPath = Join-Path $DesktopRoot "$Name.lnk"
    $sc = $wsh.CreateShortcut($lnkPath)
    $sc.TargetPath       = $Target
    $sc.Arguments        = $Arguments
    $sc.WorkingDirectory = $WorkingDir
    $sc.IconLocation     = $iconLoc
    $sc.Description      = $Description
    $sc.Save()
    Write-Host "  [OK] $lnkPath"
}

$visualItems = @(
    @{ Name = '01 Matter - Wood & Bark';              Script = '01_matter_wood_and_bark.py';       Desc = 'Generate 3 wood cuts + 5 native bark species PBR contact sheet' }
    @{ Name = '02 Matter - Architectural Surfaces';   Script = '02_matter_architectural.py';       Desc = 'Generate 6 seamless GPU architectural PBR surface packs' }
    @{ Name = '03 Flora - Foliage & Crown LAI';       Script = '03_flora_foliage_and_crown.py';    Desc = 'Generate procedural foliage atlases & verify crown_density LAI' }
    @{ Name = '04 Terrain - Uplift & Hydrology';      Script = '04_terrain_uplift_hydrology.py';   Desc = 'Generate UnifiedRootUpliftTerrain creek/mound elevation maps' }
    @{ Name = '05 Climate - Weathering Fields';       Script = '05_climate_weathering.py';         Desc = 'Compare Sierra moss vs Coastal salt-spray GPU weathering' }
    @{ Name = '06 Mechanics - Fracture & Tire Ruts';  Script = '06_mechanics_fracture_and_ruts.py';Desc = 'Orthotropic timber fracture toughness & Bekker-Wong tire ruts' }
    @{ Name = '07 Inverse - Photo to Physics';        Script = '07_inverse_photo_to_physics.py';   Desc = 'Differentiable CUDA Photo-to-Physics inverse material fit' }
    @{ Name = '08 Sensing - Multi-Modal Robotics';    Script = '08_sensing_multimodal.py';         Desc = 'Friction, 905nm LiDAR, LWIR emissivity & acoustic sensor fields' }
)

Write-Host "Installing Simulature example shortcuts -> $DesktopRoot"
foreach ($item in $visualItems) {
    $scriptPath = Join-Path $examplesDir $item.Script
    New-Shortcut `
        -Name $item.Name `
        -Target $pythonExe `
        -Arguments "`"$scriptPath`" --show" `
        -WorkingDir $examplesDir `
        -Description $item.Desc
}

New-Shortcut `
    -Name '09 Validate - Physics Gates' `
    -Target $pythonExe `
    -Arguments "`"$(Join-Path $examplesDir '09_validate_physics_gates.py')`" --pause" `
    -WorkingDir $examplesDir `
    -Description 'Run 3D cut-plane, periodic shift-equivariance & PSD validation gates'

New-Shortcut `
    -Name 'Run All Simulature Examples' `
    -Target $pythonExe `
    -Arguments "`"$(Join-Path $examplesDir 'run_all.py')`" --pause" `
    -WorkingDir $examplesDir `
    -Description 'Run all 9 Simulature standalone module examples'

Write-Host "Installed 10 Simulature shortcuts successfully."
