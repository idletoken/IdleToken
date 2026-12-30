# Optional Windows dependency. Never download an executable during startup.
# The coordinator uses the same pins when deciding whether to launch Glimmer.
function Get-GlimmerPackageFiles {
    param([Parameter(Mandatory)][string]$Source)
    $pins = Join-Path $PSScriptRoot '..\..\src\coord\strata_files.inc'
    $files = [ordered]@{}
    foreach ($line in (Get-Content -LiteralPath $pins)) {
        if ($line -match '^\{"([a-zA-Z0-9_.-]+)", "([a-f0-9]{64})"\},$') {
            $files.Add($Matches[1], $Matches[2])
        }
    }
    if ($files.Count -ne 6 -or !$files.Contains('strata-glimmer.exe')) {
        throw 'Invalid Glimmer binary allowlist'
    }
    foreach ($file in $files.Keys) {
        $path = Join-Path $Source $file
        if (!(Test-Path -LiteralPath $path -PathType Leaf) -or
            (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -ne $files[$file]) {
            throw "Missing or changed Glimmer component: $file"
        }
        $file
    }
    foreach ($file in @('BUILD.json','engine-component.json','licenses/LICENSE-strata.txt',
                         'licenses/NOTICE-glimmer.txt','licenses/microsoft-vc-runtime.txt',
                         'licenses/nvidia-cuda-runtime.txt','licenses/strata-static-components.txt')) {
        $path = Join-Path $Source $file
        if (!(Test-Path -LiteralPath $path -PathType Leaf) -or (Get-Item -LiteralPath $path).Length -eq 0) {
            throw "Missing Glimmer notice or metadata: $file"
        }
        $file
    }
}

function Copy-GlimmerPackage {
    param([Parameter(Mandatory)][string]$Source, [Parameter(Mandatory)][string]$Destination)
    $files = @(Get-GlimmerPackageFiles -Source $Source)
    New-Item -ItemType Directory -Force -Path (Join-Path $Destination 'licenses') | Out-Null
    foreach ($file in $files) {
        Copy-Item -LiteralPath (Join-Path $Source $file) -Destination (Join-Path $Destination $file) -Force
    }
    $digest = (Get-FileHash -LiteralPath (Join-Path $Destination 'strata-glimmer.exe')).Hash.ToLowerInvariant()
    [IO.File]::WriteAllText((Join-Path $Destination 'strata-glimmer.exe.sha256'),
        $digest + '  strata-glimmer.exe' + [char]10, [Text.Encoding]::ASCII)
    $files + @('strata-glimmer.exe.sha256')
}

function Test-GlimmerPackage {
    param([Parameter(Mandatory)][string]$Source)
    $null = @(Get-GlimmerPackageFiles -Source $Source)
    $record = (Get-Content -LiteralPath (Join-Path $Source 'strata-glimmer.exe.sha256') -Raw).Trim().Split(' ')[0]
    if ($record -ne (Get-FileHash -LiteralPath (Join-Path $Source 'strata-glimmer.exe')).Hash) {
        throw 'Glimmer executable digest record is missing or incorrect'
    }
}
