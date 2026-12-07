<#
.SYNOPSIS
  把本仓库推送到你自己的 GitHub / Gitee 仓库（一次性配置）。

.EXAMPLE
  # 先在自己的账号下创建一个空仓库（不要勾 README），然后：
  .\scripts\setup_github.ps1 -RepoUrl https://github.com/yourname/gformer-rechorus.git -UserName "你的名字" -UserEmail "you@example.com"

.EXAMPLE
  # 只看看会执行什么（不真的推送）
  .\scripts\setup_github.ps1 -RepoUrl https://github.com/yourname/x.git -DryRun
#>
param(
  [Parameter(Mandatory=$true)][string]$RepoUrl,
  [string]$UserName = '',
  [string]$UserEmail = '',
  [string]$Branch = 'gformer-coursework',
  [string]$RemoteName = 'mine',
  [switch]$DryRun
)

$ErrorActionPreference = 'Continue'
Set-Location (Split-Path -Parent $PSScriptRoot)
Write-Output "repo: $(Get-Location)"

if ($UserName)  { git config user.name  $UserName;  Write-Output "user.name  = $UserName" }
if ($UserEmail) { git config user.email $UserEmail; Write-Output "user.email = $UserEmail" }
Write-Output "identity: $(git config user.name) <$(git config user.email)>"

$existing = git remote
if ($existing -contains $RemoteName) {
  if ($DryRun) { Write-Output "[dry] git remote set-url $RemoteName $RepoUrl" }
  else { git remote set-url $RemoteName $RepoUrl }
} else {
  if ($DryRun) { Write-Output "[dry] git remote add $RemoteName $RepoUrl" }
  else { git remote add $RemoteName $RepoUrl }
}
Write-Output 'remotes:'
git remote -v

Write-Output 'recent commits:'
git log --oneline -5

if ($DryRun) {
  Write-Output "[dry] git push -u $RemoteName $Branch"
  Write-Output '（去掉 -DryRun 即真正推送；首次会要求输入用户名 + Personal Access Token）'
  return
}

git push -u $RemoteName $Branch
if ($LASTEXITCODE -ne 0) {
  Write-Output ''
  Write-Output '推送失败。常见原因与处理：'
  Write-Output '  1) 仓库不存在或地址错：先在 GitHub 网页建一个空仓库（不要勾 README），再核对 URL'
  Write-Output '  2) 认证失败：Password 处填 Personal Access Token（Settings -> Developer settings -> Tokens，勾 repo）'
  Write-Output '  3) 网络/代理：git config --global http.proxy http://127.0.0.1:<port> 或改用 SSH（见 README_GFormer.md）'
  exit 1
}
Write-Output ''
Write-Output '推送成功。把下面这行填进报告头部的代码仓库占位处：'
Write-Output "  $RepoUrl"