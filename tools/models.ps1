<#
.SYNOPSIS
    Moves our trained ONNX models between computers through GitHub Releases.

.DESCRIPTION
    The trained models are too big for git and change with every training run, so they
    live as files attached to releases of this repo instead. Each upload is a release
    tagged models-YYYYMMDD-HHMM holding the .onnx files plus a SHA256SUMS file; the
    release notes record the commit the models were exported from.

      .\tools\models.ps1 push                 upload models\*.onnx as a new release
      .\tools\models.ps1 pull                 download the newest models release into models\
      .\tools\models.ps1 pull -Tag models-20261126-1432
      .\tools\models.ps1 list                 show the models releases

    push skips yolox_s.onnx and yolox_nano.onnx: those are the public pretrained models
    that tools\download_models.cmake fetches. Pass -Files to upload other files, e.g. a
    training run in data\.

    pull verifies every file against SHA256SUMS. A local model that differs from the
    release is kept (with a warning) unless -Force is given.

    Needs the GitHub CLI, logged in once per computer:
      winget install GitHub.cli
      gh auth login

.PARAMETER Command
    push, pull or list.

.PARAMETER Tag
    push: tag for the new release (default models-YYYYMMDD-HHMM, local time).
    pull: release to download (default: the newest models-* release).

.PARAMETER Files
    push only: files to upload instead of models\*.onnx.

.PARAMETER Notes
    push only: a line describing the models, added to the release notes.

.PARAMETER Force
    pull only: replace local models that differ from the release.
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [ValidateSet('push', 'pull', 'list')]
    [string]$Command,
    [string]$Tag,
    [string[]]$Files,
    [string]$Notes,
    [switch]$Force
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$ModelsDir = Join-Path $Root 'models'
$TagPrefix = 'models-'
# Public pretrained models, fetched by tools\download_models.cmake instead.
$Pretrained = @('yolox_s.onnx', 'yolox_nano.onnx')

function Find-Gh {
    $cmd = Get-Command gh -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    # winget installs in one of these (machine or --scope user), but a window opened
    # before the install still has the old PATH.
    $candidates = @(
        (Join-Path $env:ProgramFiles 'GitHub CLI\gh.exe'),
        (Join-Path $env:LOCALAPPDATA 'Microsoft\WinGet\Packages\GitHub.cli_Microsoft.Winget.Source_8wekyb3d8bbwe\bin\gh.exe')
    )
    foreach ($c in $candidates) { if (Test-Path $c) { return $c } }
    throw "GitHub CLI not found. Install it with 'winget install GitHub.cli', then run 'gh auth login'."
}

$Gh = Find-Gh

function Invoke-Gh {
    # gh runs from the repo root so it picks the repo from the git remote.
    Push-Location $Root
    try {
        & $Gh @args
        if ($LASTEXITCODE -ne 0) { throw "gh $($args[0]) $($args[1]) failed (exit code $LASTEXITCODE)" }
    } finally {
        Pop-Location
    }
}

function Get-ModelReleases {
    # publishedAt, not createdAt: GitHub's createdAt is the date of the tagged commit.
    $json = Invoke-Gh release list --limit 200 --json 'tagName,publishedAt,name'
    # Windows PowerShell 5.1 emits a JSON array as one object; ForEach-Object unrolls it.
    $all = @($json | Out-String | ConvertFrom-Json | ForEach-Object { $_ })
    @($all | Where-Object { $_.tagName -and $_.tagName.StartsWith($TagPrefix) } | Sort-Object publishedAt -Descending)
}

function Get-Sha256([string]$Path) {
    (Get-FileHash -Algorithm SHA256 -LiteralPath $Path).Hash.ToLowerInvariant()
}

function Invoke-Push {
    if ($Files) {
        $paths = @($Files | ForEach-Object { (Resolve-Path -LiteralPath $_).Path })
    } else {
        $paths = @(Get-ChildItem -LiteralPath $ModelsDir -Filter '*.onnx' -File |
                   Where-Object { $Pretrained -notcontains $_.Name } |
                   ForEach-Object { $_.FullName })
    }
    if ($paths.Count -eq 0) { throw "No models to upload in $ModelsDir" }

    $names = $paths | ForEach-Object { Split-Path -Leaf $_ }
    $dupes = @($names | Group-Object | Where-Object { $_.Count -gt 1 } | ForEach-Object { $_.Name })
    if ($dupes.Count -gt 0) { throw "Two files share a name (release files are flat): $($dupes -join ', ')" }

    if (-not $Tag) { $Tag = $TagPrefix + (Get-Date -Format 'yyyyMMdd-HHmm') }
    if (-not $Tag.StartsWith($TagPrefix)) { throw "Tag must start with '$TagPrefix' so pull can find it" }

    $stage = Join-Path ([IO.Path]::GetTempPath()) ("fruitfinder-models-" + [Guid]::NewGuid())
    New-Item -ItemType Directory -Path $stage | Out-Null
    try {
        $sums = foreach ($p in $paths) { "$(Get-Sha256 $p)  $(Split-Path -Leaf $p)" }
        $sumsFile = Join-Path $stage 'SHA256SUMS'
        # LF line endings and no BOM, so sha256sum -c works on Linux too.
        [IO.File]::WriteAllText($sumsFile, (($sums -join "`n") + "`n"))

        Push-Location $Root
        try {
            $commit = (git rev-parse --short HEAD).Trim()
            $branch = (git rev-parse --abbrev-ref HEAD).Trim()
            $dirty = [bool](git status --porcelain --untracked-files=no)
        } finally {
            Pop-Location
        }

        $lines = @()
        if ($Notes) { $lines += $Notes; $lines += '' }
        $state = if ($dirty) { ' (with uncommitted changes)' } else { '' }
        $lines += "Exported from commit $commit on $branch$state."
        $lines += ''
        $lines += 'Download with `.\tools\models.ps1 pull -Tag ' + $Tag + '`.'
        $lines += ''
        $lines += '| File | MB | SHA-256 |'
        $lines += '|---|---|---|'
        foreach ($p in $paths) {
            $mb = '{0:N1}' -f ((Get-Item -LiteralPath $p).Length / 1MB)
            $lines += "| $(Split-Path -Leaf $p) | $mb | ``$(Get-Sha256 $p)`` |"
        }
        $notesFile = Join-Path $stage 'notes.md'
        [IO.File]::WriteAllText($notesFile, ($lines -join "`n") + "`n")

        Write-Host "Uploading $($paths.Count) model(s) as release $Tag :"
        $names | ForEach-Object { Write-Host "  $_" }
        # --target: the tag goes on the branch tip on GitHub, which must exist there.
        Invoke-Gh release create $Tag @paths $sumsFile --title $Tag --notes-file $notesFile --target $branch --latest=false
        if ($dirty) { Write-Warning "Uncommitted changes: the release notes say so, but the exact code is not on GitHub." }
    } finally {
        Remove-Item -LiteralPath $stage -Recurse -Force -ErrorAction SilentlyContinue
    }
}

function Invoke-Pull {
    if (-not $Tag) {
        $releases = Get-ModelReleases
        if ($releases.Count -eq 0) { throw "No $TagPrefix* releases on GitHub yet. Upload with: .\tools\models.ps1 push" }
        $Tag = $releases[0].tagName
    }
    New-Item -ItemType Directory -Path $ModelsDir -Force | Out-Null
    $stage = Join-Path $ModelsDir ('.download-' + $Tag)
    if (Test-Path $stage) { Remove-Item -LiteralPath $stage -Recurse -Force }
    New-Item -ItemType Directory -Path $stage | Out-Null
    try {
        Write-Host "Checking release $Tag ..."
        # The checksums first, so only missing or changed models are downloaded.
        Invoke-Gh release download $Tag --pattern 'SHA256SUMS' --dir $stage
        $sumsFile = Join-Path $stage 'SHA256SUMS'
        if (-not (Test-Path $sumsFile)) { throw "Release $Tag has no SHA256SUMS file" }
        $entries = @(foreach ($line in (Get-Content -LiteralPath $sumsFile)) {
            if ($line -match '^([0-9a-f]{64})\s+\*?(.+)$') {
                [pscustomobject]@{ Sha = $Matches[1]; Name = $Matches[2].Trim() }
            }
        })
        if ($entries.Count -eq 0) { throw "SHA256SUMS of release $Tag lists no files" }

        $kept = 0
        foreach ($e in $entries) {
            $dest = Join-Path $ModelsDir $e.Name
            if (Test-Path $dest) {
                if ((Get-Sha256 $dest) -eq $e.Sha) {
                    Write-Host "  $($e.Name): already up to date"
                    continue
                }
                if (-not $Force) {
                    Write-Warning "$($e.Name): local file differs from $Tag, kept it (use -Force to replace)"
                    $kept++
                    continue
                }
            }
            Write-Host "  $($e.Name): downloading ..."
            Invoke-Gh release download $Tag --pattern $e.Name --dir $stage
            $got = Join-Path $stage $e.Name
            if (-not (Test-Path $got)) { throw "$($e.Name) is listed in SHA256SUMS but missing from release $Tag" }
            if ((Get-Sha256 $got) -ne $e.Sha) { throw "$($e.Name): checksum mismatch, download corrupted" }
            Move-Item -LiteralPath $got -Destination $dest -Force
            Write-Host "  $($e.Name): updated"
        }
        Write-Host "Models from $Tag are in $ModelsDir (checksums OK)."
        if ($kept -gt 0) { Write-Host "$kept local model(s) left unchanged." }
    } finally {
        Remove-Item -LiteralPath $stage -Recurse -Force -ErrorAction SilentlyContinue
    }
}

function Invoke-List {
    $releases = Get-ModelReleases
    if ($releases.Count -eq 0) { Write-Host "No $TagPrefix* releases yet."; return }
    foreach ($r in $releases) {
        $when = ([datetime]$r.publishedAt).ToLocalTime().ToString('yyyy-MM-dd HH:mm')
        Write-Host ("{0}  {1}" -f $r.tagName, $when)
    }
}

switch ($Command) {
    'push' { Invoke-Push }
    'pull' { Invoke-Pull }
    'list' { Invoke-List }
}
