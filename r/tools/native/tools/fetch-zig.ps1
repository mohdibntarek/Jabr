# Print the path of a Zig that can build libjabr, downloading the release
# pinned in zig-pins.txt into a per-user cache when needed (Windows version
# of fetch-zig.sh; Windows PowerShell 5.1 or PowerShell 7).
#
# The archive is verified against the SHA-256 in zig-pins.txt (never against
# the server) before it is unpacked. Messages go to stderr; the only stdout
# line is the Zig path.
#
# Settings:
#   JABR_ZIG_DOWNLOAD=0   never download: exit status 3, and callers use
#                         zig on PATH instead
#   JABR_CACHE_DIR        cache directory (default: %LOCALAPPDATA%\jabr)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
# Messages in UTF-8 too. Setting this throws without a console (e.g. a
# detached process); the messages then just use the console's code page.
try { [Console]::OutputEncoding = New-Object Text.UTF8Encoding $false } catch { }

# Callers decode the printed path as UTF-8 (a user profile path may not be
# ASCII), so it is written as UTF-8 bytes, without a byte-order mark (which
# would become part of the path) and whatever the console's encoding.
function Write-Path([string]$path) {
    $bytes = (New-Object Text.UTF8Encoding $false).GetBytes("$path`n")
    $stdout = [Console]::OpenStandardOutput()
    $stdout.Write($bytes, 0, $bytes.Length)
    $stdout.Flush()
}

function Fail([string]$message, [int]$code = 1) {
    [Console]::Error.WriteLine("fetch-zig: $message")
    exit $code
}

$flag = "$env:JABR_ZIG_DOWNLOAD".Trim().ToLowerInvariant()
if ($flag -in @('0', 'false', 'no', 'off')) {
    # Callers then use zig on PATH.
    exit 3
} elseif ($flag -notin @('', '1', 'true', 'yes', 'on')) {
    Fail "JABR_ZIG_DOWNLOAD=$env:JABR_ZIG_DOWNLOAD is not a boolean (use 1/true/yes/on or 0/false/no/off)"
}

$pins = Join-Path $PSScriptRoot 'zig-pins.txt'
if (-not (Test-Path -LiteralPath $pins)) { Fail "missing $pins" }
$lines = Get-Content -LiteralPath $pins | Where-Object { $_ -and -not $_.StartsWith('#') }
$version = ($lines | Where-Object { $_ -match '^version\s' } | ForEach-Object { ($_ -split '\s+')[1] }) | Select-Object -First 1
if (-not $version) { Fail "no version in $pins" }

$machine = $env:PROCESSOR_ARCHITEW6432
if (-not $machine) { $machine = $env:PROCESSOR_ARCHITECTURE }
switch ($machine) {
    'AMD64' { $arch = 'x86_64' }
    'ARM64' { $arch = 'aarch64' }
    'x86' { $arch = 'x86' }
    default { Fail "no Zig $version download is pinned for Windows on $machine; install Zig $version and set JABR_ZIG" }
}
$platform = "$arch-windows"
$entry = $lines | Where-Object { ($_ -split '\s+')[0] -eq $platform } | Select-Object -First 1
if (-not $entry) { Fail "no Zig $version download is pinned for $platform; install Zig $version and set JABR_ZIG" }
$parts = $entry -split '\s+'
$archive = $parts[1]
$sha = $parts[2].ToLowerInvariant()

$cache = $env:JABR_CACHE_DIR
if (-not $cache) {
    if (-not $env:LOCALAPPDATA) { Fail "LOCALAPPDATA is not set, so there is no user cache for Zig; set JABR_CACHE_DIR to a writable directory" }
    $cache = Join-Path $env:LOCALAPPDATA 'jabr'
}
# Callers run the printed path from another directory, so it must be
# absolute.
$cache = [IO.Path]::GetFullPath($cache)
$dest = Join-Path $cache "zig-$version-$platform"
$zig = Join-Path $dest 'zig.exe'

# A cached Zig is run without re-verifying it, so only a cache owned by this
# user, the Administrators group or SYSTEM, that no one else can write to, is
# used: in a shared directory another user could plant a different zig.exe
# (on Windows, overwriting a file keeps its owner, so the ACL is checked too).
# SIDs, not names, which are localized.
$trustedOwners = @([Security.Principal.WindowsIdentity]::GetCurrent().User.Value, 'S-1-5-32-544', 'S-1-5-18')
# CREATOR OWNER only ever grants a file's own creator.
$trustedWriters = $trustedOwners + 'S-1-3-0'
# WriteData, AppendData, WriteExtendedAttributes, DeleteSubdirectoriesAndFiles,
# WriteAttributes, Delete, ChangePermissions, TakeOwnership, GENERIC_ALL and
# GENERIC_WRITE.
$writeMask = 0x2 -bor 0x4 -bor 0x10 -bor 0x40 -bor 0x100 -bor 0x10000 -bor 0x40000 -bor 0x80000 -bor 0x10000000 -bor 0x40000000
function Assert-Trusted([string]$path) {
    $acl = Get-Acl -LiteralPath $path
    $owner = $acl.GetOwner([Security.Principal.SecurityIdentifier]).Value
    if ($owner -notin $trustedOwners) {
        Fail "not using ${path}: it is owned by another user ($owner), so a Zig there could be replaced by someone else; set JABR_CACHE_DIR to a directory only you can write to"
    }
    # Inherit-only entries count too: they apply to everything inside.
    foreach ($rule in $acl.GetAccessRules($true, $true, [Security.Principal.SecurityIdentifier])) {
        if ($rule.AccessControlType -ne 'Allow') { continue }
        if ($rule.IdentityReference.Value -in $trustedWriters) { continue }
        if (([int64]$rule.FileSystemRights -band $writeMask) -ne 0) {
            Fail "not using ${path}: $($rule.IdentityReference.Value) can write to it, so a Zig there could be replaced by someone else; set JABR_CACHE_DIR to a directory only you can write to"
        }
    }
}

# Every directory above the cache too: renaming a directory takes Delete on
# it or DeleteSubdirectoriesAndFiles on its parent, after which another user
# could put a different cache in its place. Only those rights (and taking
# over the ACL) matter here; creating new folders, which C:\ allows every
# user, does not. Inherit-only entries do not apply to the directory itself.
# TrustedInstaller owns C:\ and system folders, and has full control of
# C:\Windows and C:\Windows\System32, which hold SYSTEM's own profile (a CI
# agent run as a service). The built-in LOCAL SERVICE and NETWORK SERVICE
# accounts are operating-system identities no user can log on as; GitHub's
# Windows runners, for one, have NETWORK SERVICE own the D:\ volume root.
$trustedInstaller = 'S-1-5-80-956008885-3418522649-1831038044-1853292631-2271478464'
$serviceAccounts = @('S-1-5-19', 'S-1-5-20')
$ancestorOwners = $trustedOwners + $trustedInstaller + $serviceAccounts
$ancestorWriters = $trustedWriters + $trustedInstaller + $serviceAccounts
# DeleteSubdirectoriesAndFiles, Delete, ChangePermissions, TakeOwnership,
# GENERIC_ALL and GENERIC_WRITE.
$renameMask = 0x40 -bor 0x10000 -bor 0x40000 -bor 0x80000 -bor 0x10000000 -bor 0x40000000
function Assert-TrustedAncestors([string]$path) {
    $dir = [IO.Path]::GetDirectoryName($path)
    while ($dir) {
        if (Test-Path -LiteralPath $dir) {
            $acl = Get-Acl -LiteralPath $dir
            $owner = $acl.GetOwner([Security.Principal.SecurityIdentifier]).Value
            if ($owner -notin $ancestorOwners) {
                Fail "not using ${cache}: ${dir} above it is owned by another user ($owner), who could replace the cache; set JABR_CACHE_DIR to a directory only you can write to"
            }
            foreach ($rule in $acl.GetAccessRules($true, $true, [Security.Principal.SecurityIdentifier])) {
                if ($rule.AccessControlType -ne 'Allow') { continue }
                if (($rule.PropagationFlags -band [Security.AccessControl.PropagationFlags]::InheritOnly) -ne 0) { continue }
                if ($rule.IdentityReference.Value -in $ancestorWriters) { continue }
                if (([int64]$rule.FileSystemRights -band $renameMask) -ne 0) {
                    Fail "not using ${cache}: $($rule.IdentityReference.Value) can rename or replace ${dir} above it; set JABR_CACHE_DIR to a directory only you can write to"
                }
            }
        }
        $dir = [IO.Path]::GetDirectoryName($dir)
    }
}
Assert-TrustedAncestors $cache

if (Test-Path -LiteralPath $zig -PathType Leaf) {
    Assert-Trusted $cache
    Assert-Trusted $dest
    Assert-Trusted $zig
    Write-Path $zig
    exit 0
}

$created = -not (Test-Path -LiteralPath $cache)
New-Item -ItemType Directory -Force -Path $cache | Out-Null
if ($created) {
    # Private from the start, rather than inheriting what its location
    # grants others (e.g. Authenticated Users under C:\).
    $private = New-Object Security.AccessControl.DirectorySecurity
    $private.SetAccessRuleProtection($true, $false)
    foreach ($sid in $trustedOwners) {
        $private.AddAccessRule((New-Object Security.AccessControl.FileSystemAccessRule(
                    (New-Object Security.Principal.SecurityIdentifier $sid), 'FullControl',
                    'ContainerInherit, ObjectInherit', 'None', 'Allow')))
    }
    Set-Acl -LiteralPath $cache -AclObject $private
}
Assert-Trusted $cache
$work = Join-Path $cache (".fetch." + [Guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $work | Out-Null
try {
    # TLS 1.2 for Windows PowerShell 5.1.
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

    # The Zig project asks automated downloaders to prefer its community
    # mirrors (in random order), with ziglang.org as the last resort. The
    # pinned hash makes every source equally trustworthy.
    $sources = @()
    try {
        $list = (Invoke-WebRequest -UseBasicParsing -TimeoutSec 60 -Uri 'https://ziglang.org/download/community-mirrors.txt').Content
        if ($list -is [byte[]]) { $list = [Text.Encoding]::UTF8.GetString($list) }
        $mirrors = @($list -split "`n" | ForEach-Object { $_.Trim() } | Where-Object { $_ -like 'https://*' })
        # Only a non-empty list is shuffled: in PowerShell 7, Get-Random
        # -Count without pipeline input generates that many random numbers.
        if ($mirrors.Count -gt 0) {
            $sources = @($mirrors | Get-Random -Count $mirrors.Count | ForEach-Object { "$_/$archive" + '?source=jabr' })
        }
    } catch { }
    $sources += "https://ziglang.org/download/$version/$archive"

    [Console]::Error.WriteLine("fetch-zig: downloading Zig $version for $platform (about 100 MB) into $cache")
    $file = Join-Path $work $archive
    $ok = $false
    $lastError = 'no source was tried'
    foreach ($url in $sources) {
        try {
            # A source that stalls is abandoned after 30 minutes.
            Invoke-WebRequest -UseBasicParsing -TimeoutSec 1800 -Uri $url -OutFile $file
        } catch {
            # Shown if every source fails, so a network problem (proxy,
            # certificates) is visible.
            $lastError = "${url}: $_"
            continue
        }
        $got = (Get-FileHash -Algorithm SHA256 -LiteralPath $file).Hash.ToLowerInvariant()
        if ($got -eq $sha) { $ok = $true; break }
        [Console]::Error.WriteLine("fetch-zig: $url has the wrong SHA-256 ($got); trying the next source")
        $lastError = "$url had the wrong SHA-256"
    }
    if (-not $ok) { Fail "could not download a verified $archive (last error: $lastError); check the network, or install Zig $version and set JABR_ZIG" }

    $x = Join-Path $work 'x'
    Expand-Archive -LiteralPath $file -DestinationPath $x
    $top = Join-Path $x ([IO.Path]::GetFileNameWithoutExtension($archive))
    if (-not (Test-Path -LiteralPath (Join-Path $top 'zig.exe') -PathType Leaf)) {
        Fail "$archive did not contain zig.exe"
    }
    # Install under a lock (creating a directory is atomic), so concurrent
    # fetches never remove a copy another process has just installed and may
    # be running. Another process may have finished first; either copy is the
    # same release.
    $lock = "$dest.lock"
    $waited = 0
    while ($true) {
        try { [void][IO.Directory]::CreateDirectory($cache); New-Item -ItemType Directory -Path $lock -ErrorAction Stop | Out-Null; break } catch {
            if ($waited -ge 120) {
                # Not held, but it cannot be created: report why.
                if (-not (Test-Path -LiteralPath $lock)) { Fail "could not create the lock ${lock}: $_" }
                Fail "$lock has been held for two minutes; if no other Jabr build is fetching Zig, delete it and retry"
            }
            Start-Sleep -Seconds 1
            $waited++
        }
    }
    try {
        if (-not (Test-Path -LiteralPath $zig -PathType Leaf)) {
            # A $dest without zig.exe is a leftover (an interrupted removal, a
            # hand-edited cache) and is replaced.
            if (Test-Path -LiteralPath $dest) { Remove-Item -LiteralPath $dest -Recurse -Force }
            try { Move-Item -LiteralPath $top -Destination $dest } catch { Fail "could not move Zig into ${dest}: $_" }
        }
    } finally {
        Remove-Item -LiteralPath $lock -Force -ErrorAction SilentlyContinue
    }
} finally {
    Remove-Item -LiteralPath $work -Recurse -Force -ErrorAction SilentlyContinue
}
# Also when another process installed it first: the same checks as for a
# cached copy.
Assert-Trusted $dest
Assert-Trusted $zig
Write-Path $zig
