Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
$form = New-Object Windows.Forms.Form
$form.Text = 'RecipeRAG | DeepSeek API'
$form.ClientSize = New-Object Drawing.Size(495,170)
$form.StartPosition = 'CenterScreen'
$form.TopMost = $true
$label = New-Object Windows.Forms.Label
$label.SetBounds(16,14,465,48)
$label.Text = "请粘贴 DeepSeek API Key。仅在本机使用 Windows 账户加密保存。保存后刷新页面。实际发起在线查询时会消耗 API 额度。"
$box = New-Object Windows.Forms.TextBox
$box.SetBounds(16,65,460,28)
$box.UseSystemPasswordChar = $true
$ok = New-Object Windows.Forms.Button
$ok.SetBounds(260,110,215,40)
$ok.Text = '保存密钥'
$ok.Add_Click({
  if ($box.Text.Trim() -notmatch '^sk-[A-Za-z0-9_-]{16,}$') { $label.Text='密钥格式不正确，请检查后重新粘贴。'; return }
  $ErrorActionPreference="Stop"
  try {
  $dir=Join-Path $env:LOCALAPPDATA 'RecipeRAG'
  New-Item -ItemType Directory -Path $dir -Force | Out-Null
  ConvertTo-SecureString $box.Text.Trim() -AsPlainText -Force | ConvertFrom-SecureString | Set-Content -LiteralPath (Join-Path $dir 'deepseek.dpapi') -Encoding Ascii
  $form.DialogResult = [Windows.Forms.DialogResult]::OK
  } catch { $label.Text="保存失败，请检查本机账户写入权限。"; return }
  $box.Clear()
  $form.Close()
})
$form.Controls.AddRange(@($label,$box,$ok))
$form.AcceptButton=$ok
$result=$form.ShowDialog()
$form.Dispose()

if($result -ne [Windows.Forms.DialogResult]::OK){exit 1}
