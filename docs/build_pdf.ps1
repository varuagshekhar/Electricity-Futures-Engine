# Turns docs/paper.html into docs/paper.pdf using Microsoft Edge.
$html = (Resolve-Path "$PSScriptRoot\paper.html").Path
$edge = "${env:ProgramFiles(x86)}\Microsoft\Edge\Application\msedge.exe"
Start-Process $edge -Wait -ArgumentList "--headless", "--disable-gpu", "--no-pdf-header-footer", "--user-data-dir=`"$env:TEMP\paper-pdf`"", "--print-to-pdf=`"$PSScriptRoot\paper.pdf`"", "`"file:///$($html.Replace('\','/').Replace(' ','%20'))`""
