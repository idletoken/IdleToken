# Some WinLibs releases add a default manifest even though the coordinator
# supplies its own UTF-8 / long-path manifest. Override *only* that optional
# endfile for this link. Do not modify the compiler or the installed specs.
$ErrorActionPreference = 'Stop'
$specs = @(& gcc -dumpspecs)
if ($LASTEXITCODE -ne 0) { throw 'Cannot inspect the selected GCC specs.' }
$index = [Array]::IndexOf($specs, '*endfile:')
$rule = '%{!shared:%:if-exists(default-manifest.o%s)}'
if ($index -lt 0 -or $index + 1 -ge $specs.Count -or !$specs[$index+1].Contains($rule)) {
    throw 'Unknown default-manifest rule. Review the GCC endfile specs before overriding them.'
}
$line = $specs[$index+1].Replace($rule,'')
if ($line.Contains('default-manifest.o') -or !$line.Contains('crtend.o')) {
    throw 'Unexpected GCC endfile rule.'
}
$root = Split-Path -Parent $PSScriptRoot
[IO.File]::WriteAllText((Join-Path $root 'c_idletoken_coord.specs'),
    "*endfile:`n$line`n`n", [Text.Encoding]::ASCII)
