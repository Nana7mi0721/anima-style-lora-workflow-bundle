<#
.SYNOPSIS
把旧 anima_lora/models 迁移到插件独立的模型根目录（默认 E:\LoRA_Train\models）。

.DESCRIPTION
默认：同一磁盘内移动（秒级），随后在旧路径创建一个指向新路径的 junction，
这样还在用 anima_lora 的其他工具不会立刻断掉。

用 -Copy 保留旧目录做只复制迁移；用 -NoLegacyLink 不留旧路径入口；
用 -WhatIf 只看将要做什么。

.EXAMPLE
  pwsh -NoProfile -File scripts/migrate-models.ps1 -WhatIf
  pwsh -NoProfile -File scripts/migrate-models.ps1
#>
[CmdletBinding(SupportsShouldProcess = $true)]
param(
  [string]$Source = 'E:\LoRA_Train\anima_lora\models',
  [string]$Target = 'E:\LoRA_Train\models',
  [switch]$Copy,
  [switch]$NoLegacyLink
)

$ErrorActionPreference = 'Stop'

if (-not (Test-Path -LiteralPath $Source -PathType Container)) {
  throw "源目录不存在：$Source"
}
$src = (Resolve-Path -LiteralPath $Source).Path.TrimEnd('\')
$sourceItem = Get-Item -LiteralPath $Source -Force
if ($sourceItem.LinkType) {
  throw "源目录已经是链接（$($sourceItem.LinkType)）：$Source —— 不需要再次迁移"
}

$sourceRoot = [System.IO.Path]::GetPathRoot($src)
$targetRoot = [System.IO.Path]::GetPathRoot($Target)
if (-not $Copy -and $sourceRoot -ne $targetRoot) {
  Write-Host "提示：源与目标不在同一磁盘（$sourceRoot -> $targetRoot），Move-Item 会退化为复制+删除，耗时较长；建议改用 -Copy 保留旧目录。"
}

if (Test-Path -LiteralPath $Target) {
  $targetItem = Get-Item -LiteralPath $Target -Force
  if ($targetItem.LinkType) {
    throw "目标已存在且是链接：$Target（先手动确认/移除）"
  }
  if (-not $targetItem.PSIsContainer) {
    throw "目标已存在且不是目录：$Target"
  }
  $existing = @(Get-ChildItem -LiteralPath $Target -Force)
  if ($existing.Count -gt 0) {
    throw "目标目录非空：$Target（迁移前请确认是否已经迁过）"
  }
} else {
  $parent = Split-Path -Parent $Target
  if (-not (Test-Path -LiteralPath $parent -PathType Container)) {
    New-Item -ItemType Directory -Path $parent -Force | Out-Null
  }
  if ($PSCmdlet.ShouldProcess($Target, '创建目标目录')) {
    New-Item -ItemType Directory -Path $Target -Force | Out-Null
  }
}

if (-not $Copy) {
  if ($PSCmdlet.ShouldProcess($Source, "移动到 $Target")) {
    # 目标目录已存在且为空时，Move-Item 会把源目录本身放到目标下面；
    # 先把空目标删掉，确保 move 的语义是「目录改名」。
    if ((Test-Path -LiteralPath $Target) -and @(Get-ChildItem -LiteralPath $Target -Force).Count -eq 0) {
      Remove-Item -LiteralPath $Target -Force
    }
    Move-Item -LiteralPath $Source -Destination $Target
  }
} else {
  if ($PSCmdlet.ShouldProcess($Source, "复制到 $Target")) {
    # LiteralPath 不展开通配符；必须用 Get-ChildItem 枚举后再管道复制。
    Get-ChildItem -LiteralPath $Source -Force | Copy-Item -Destination $Target -Recurse -Force
  }
}

if (-not $NoLegacyLink -and -not (Test-Path -LiteralPath $Source)) {
  if ($PSCmdlet.ShouldProcess($Source, "创建指向 $Target 的 junction")) {
    New-Item -ItemType Junction -Path $Source -Target $Target | Out-Null
  }
}

Write-Host "完成：$Target"
if (Test-Path -LiteralPath $Source) {
  $item = Get-Item -LiteralPath $Source -Force
  if ($item.LinkType) { Write-Host "旧路径保留为 $($item.LinkType)：$Source -> $($item.Target)" }
}
