$ErrorActionPreference = 'Stop'
$dir = Join-Path $PSScriptRoot 'public/examples'
[void][IO.Directory]::CreateDirectory($dir)
$pdf = Join-Path $dir 'policy.pdf'
$wav = Join-Path $dir 'amendment.wav'
if (!(Test-Path $pdf)) {
    $stream = "BT /F1 16 Tf 60 730 Td (Demo policy: Project submissions) Tj 0 -32 Td (Teams must submit their project by December 10.) Tj ET"
    $objects = @('<< /Type /Catalog /Pages 2 0 R >>','<< /Type /Pages /Kids [3 0 R] /Count 1 >>','<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>','<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>',"<< /Length $($stream.Length) >>`nstream`n$stream`nendstream")
    $body = "%PDF-1.4`n"
    $xref = "0000000000 65535 f `n"
    for ($i=0; $i -lt $objects.Length; $i++) {
        $xref += ('{0:D10} 00000 n ' -f $body.Length) + "`n"
        $body += "$($i+1) 0 obj`n$($objects[$i])`nendobj`n"
    }
    $offset = $body.Length
    $body += "xref`n0 6`n${xref}trailer`n<< /Size 6 /Root 1 0 R >>`nstartxref`n$offset`n%%EOF`n"
    [IO.File]::WriteAllText($pdf,$body,[Text.Encoding]::ASCII)
}
if (!(Test-Path $wav)) {
    Add-Type -AssemblyName System.Speech
    $voice = New-Object System.Speech.Synthesis.SpeechSynthesizer
    try {
        $voice.SetOutputToWaveFile($wav)
        $voice.Speak('For this fictional event, final year teams may submit by December fifteenth. The original December tenth deadline applies to everyone else.')
    } finally { $voice.Dispose() }
}
