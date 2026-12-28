# Exporter rapport.html en Word et en PDF. Demande Microsoft Word.
# powershell -ExecutionPolicy Bypass -File report\exporter.ps1
$d = $PSScriptRoot
$w = New-Object -ComObject Word.Application
$w.Visible = $false; $w.DisplayAlerts = 0
try {
  $doc = $w.Documents.Open("$d\rapport.html", $false, $true)
  $doc.ActiveWindow.View.Type = 3
  foreach ($i in @($doc.InlineShapes)) {
    if ($i.LinkFormat) { $i.LinkFormat.SavePictureWithDocument = $true; $i.LinkFormat.BreakLink() }
    $i.Range.ParagraphFormat.KeepWithNext = -1
  }
  $s = $doc.PageSetup
  $s.PageWidth = 595.3; $s.PageHeight = 841.9; $s.TopMargin = 57; $s.BottomMargin = 57; $s.LeftMargin = 62; $s.RightMargin = 62
  foreach ($t in $doc.Tables) {
    $t.AllowAutoFit = $false
    $n = $t.Columns.Count; $premiere = 160; $total = 470
    for ($c = 1; $c -le $n; $c++) {
      $t.Columns.Item($c).PreferredWidthType = 3
      $t.Columns.Item($c).PreferredWidth = [single]$(if ($c -eq 1) { $premiere } else { ($total - $premiere) / ($n - 1) })
      $t.Columns.Item($c).Width = [single]$(if ($c -eq 1) { $premiere } else { ($total - $premiere) / ($n - 1) })
    }
    $p = $t.Range.ParagraphFormat
    $p.KeepWithNext = -1; $p.SpaceBefore = 0; $p.SpaceAfter = 0; $p.SpaceBeforeAuto = 0; $p.SpaceAfterAuto = 0; $p.LineSpacingRule = 0
    $t.Rows.AllowBreakAcrossPages = 0
    for ($r = 1; $r -le $t.Rows.Count; $r++) { $t.Cell($r, 1).Range.ParagraphFormat.Alignment = 0 }
  }
  [void]$doc.Sections.Item(1).Footers.Item(1).PageNumbers.Add(1)
  $doc.SaveAs2("$d\Relief3D_rapport.docx", 16)
  $doc.ExportAsFixedFormat("$d\Relief3D_rapport.pdf", 17)
  "Pages : $($doc.ComputeStatistics(2))"
} finally {
  if ($doc) { $doc.Close([ref]0) }
  $w.Quit([ref]0); [void][Runtime.InteropServices.Marshal]::ReleaseComObject($w) }
