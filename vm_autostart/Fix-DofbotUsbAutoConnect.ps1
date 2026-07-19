[CmdletBinding()]
param(
    [string]$VmxPath
)

$ErrorActionPreference = "Stop"

$CameraRule = "vid:0c45 pid:6340 autoclean:0"
$ArmRule = "vid:1a86 pid:7523 autoclean:0"

function Get-VmrunPath {
    $candidates = @(
        "C:\Program Files (x86)\VMware\VMware Workstation\vmrun.exe",
        "C:\Program Files\VMware\VMware Workstation\vmrun.exe"
    )
    return $candidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
}

function Get-RunningVmxPaths {
    $vmrun = Get-VmrunPath
    if (-not $vmrun) {
        return @()
    }

    $lines = @(& $vmrun list 2>$null)
    if ($LASTEXITCODE -ne 0 -or $lines.Count -lt 2) {
        return @()
    }
    return @($lines | Select-Object -Skip 1 | Where-Object { Test-Path -LiteralPath $_ })
}

function Get-KnownVmxPaths {
    $found = [System.Collections.Generic.List[string]]::new()

    foreach ($path in Get-RunningVmxPaths) {
        $found.Add($path)
    }

    $inventory = Join-Path $env:APPDATA "VMware\inventory.vmls"
    if (Test-Path -LiteralPath $inventory) {
        foreach ($line in Get-Content -LiteralPath $inventory) {
            if ($line -match '^vmlist\d+\.config\s*=\s*"(.+)"\s*$') {
                $path = $Matches[1].Replace('\\', '\')
                if (Test-Path -LiteralPath $path) {
                    $found.Add($path)
                }
            }
        }
    }

    $roots = @(
        (Join-Path $env:USERPROFILE "Documents\Virtual Machines"),
        $(if ($env:OneDrive) { Join-Path $env:OneDrive "Documents\Virtual Machines" })
    ) | Where-Object { $_ -and (Test-Path -LiteralPath $_) } | Select-Object -Unique

    foreach ($root in $roots) {
        foreach ($file in Get-ChildItem -LiteralPath $root -Filter *.vmx -File -Recurse -ErrorAction SilentlyContinue) {
            $found.Add($file.FullName)
        }
    }

    return @(
        $found |
            ForEach-Object { [System.IO.Path]::GetFullPath($_) } |
            Select-Object -Unique
    )
}

if (-not $VmxPath) {
    $known = @(Get-KnownVmxPaths)
    if ($known.Count -eq 1) {
        $VmxPath = $known[0]
    }
    elseif ($known.Count -gt 1) {
        Write-Host "Detected VMware configuration files:"
        for ($index = 0; $index -lt $known.Count; $index++) {
            Write-Host ("[{0}] {1}" -f ($index + 1), $known[$index])
        }
        $selection = [int](Read-Host "Select the DOFBOT Ubuntu VM")
        if ($selection -lt 1 -or $selection -gt $known.Count) {
            throw "Invalid selection."
        }
        $VmxPath = $known[$selection - 1]
    }
    else {
        $VmxPath = Read-Host "Enter the full path to the Ubuntu .vmx file"
    }
}

$VmxPath = [System.IO.Path]::GetFullPath($VmxPath)
if (-not (Test-Path -LiteralPath $VmxPath -PathType Leaf)) {
    throw "VMX file not found: $VmxPath"
}

$running = @(Get-RunningVmxPaths | ForEach-Object { [System.IO.Path]::GetFullPath($_) })
if ($running -contains $VmxPath) {
    throw "The VM is still running. Shut it down completely (do not suspend it), then run this script again."
}

$confirmation = Read-Host "Confirm the VM is fully powered off, not suspended [y/N]"
if ($confirmation -notmatch '^(y|yes)$') {
    throw "Cancelled without changing the VMX file."
}

$timestamp = Get-Date -Format "yyyyMMdd-HHmmss"
$backupPath = "$VmxPath.usb-backup-$timestamp"
Copy-Item -LiteralPath $VmxPath -Destination $backupPath -Force

$lines = [System.Collections.Generic.List[string]]::new()
foreach ($line in [System.IO.File]::ReadAllLines($VmxPath)) {
    if ($line -eq "# DOFBOT USB auto-connect") {
        continue
    }
    if ($line -match '^\s*usb\.autoConnect\.device\d+\s*=\s*"(.*)"\s*$') {
        $value = $Matches[1].ToLowerInvariant()
        $isCamera = ($value -match 'vid:(0x)?0c45') -and ($value -match 'pid:(0x)?6340')
        $isArm = ($value -match 'vid:(0x)?1a86') -and ($value -match 'pid:(0x)?7523')
        $isLegacyCamera = $value -match '0x0c45:0x6340'
        $isLegacyArm = $value -match '0x1a86:0x7523'
        if ($isCamera -or $isArm -or $isLegacyCamera -or $isLegacyArm) {
            continue
        }
    }
    $lines.Add($line)
}

$usedIndexes = [System.Collections.Generic.HashSet[int]]::new()
foreach ($line in $lines) {
    if ($line -match '^\s*usb\.autoConnect\.device(\d+)\s*=') {
        [void]$usedIndexes.Add([int]$Matches[1])
    }
}

function Get-FreeDeviceIndex([int]$StartAt) {
    $index = $StartAt
    while ($usedIndexes.Contains($index)) {
        $index++
    }
    [void]$usedIndexes.Add($index)
    return $index
}

$cameraIndex = Get-FreeDeviceIndex 0
$armIndex = Get-FreeDeviceIndex ($cameraIndex + 1)
$lines.Add("# DOFBOT USB auto-connect")
$lines.Add(('usb.autoConnect.device{0} = "{1}"' -f $cameraIndex, $CameraRule))
$lines.Add(('usb.autoConnect.device{0} = "{1}"' -f $armIndex, $ArmRule))

$utf8NoBom = [System.Text.UTF8Encoding]::new($false)
[System.IO.File]::WriteAllLines($VmxPath, $lines, $utf8NoBom)

Write-Host "Updated: $VmxPath"
Write-Host "Backup:  $backupPath"
Write-Host "Camera:  $CameraRule"
Write-Host "Arm:     $ArmRule"
Write-Host "Start the VM. Both USB devices should attach automatically at boot and after a physical replug."
