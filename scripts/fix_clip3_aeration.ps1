# Fixes Clip 3 (aeration tank) text and its first-frame reference prompt through the
# running studio's API. Makes NO paid calls: it only edits text and saves a prompt.
# Usage (studio must be running):  powershell -ExecutionPolicy Bypass -File .\scripts\fix_clip3_aeration.ps1
$base = "http://127.0.0.1:8765/api/projects/proj_e01ed98522"
$clip = "clip_600ecb63"
$slot = "ref_4fc8c4dd"

$clipPatch = @{
  visual_description = "Side cutaway of a deep concrete aeration tank full of opaque greyish-brown mixed liquor; dense clouds of fine bubbles rise from a grid of floor diffusers and the whole tank churns in a rolling circulation with a bubbling, turbulent surface."
  action             = "Fine air bubbles start to rise from the floor diffusers, quickly becoming dense curtains of bubbles; the greyish-brown water begins to roll and circulate through the whole tank, and the surface boils with turbulence as oxygen mixes in."
  negative_prompt    = "people, text, labels, logos, sludge bed, settled sludge, clear water, waterfall, outlet weir, fountain jets, separate vertical water columns"
  visual_continuity  = "Same paved grey plant yard and overcast sky as the earlier scenes; same concrete and steel materials; the water is opaque greyish-brown mixed liquor throughout."
  continuity         = @{
    required_start_state = "The aeration tank is full of calm, opaque greyish-brown mixed liquor; the floor diffusers are idle and no sludge layer is present."
  }
} | ConvertTo-Json -Depth 4

$refPatch = @{
  prompt_override = "Side cutaway of a deep rectangular concrete aeration tank at a municipal wastewater treatment plant, front wall cut away to show the inside. The tank is completely full of calm, opaque greyish-brown mixed liquor (wastewater with suspended biological floc), so the water is murky, not clear. A regular grid of round membrane disc air diffusers sits directly on the clean concrete floor, connected by a steel air header pipe; only a few first fine bubbles are starting to rise. No sludge layer, no outlet weir, no waterfall. Grey concrete and galvanised steel, soft overcast daylight, paved grey plant yard and overcast sky in the background, photorealistic industrial look. No people, no text, no labels."
  negative_prompt_override = "clear water, sludge bed, settled sludge, waterfall, outlet weir, fountains, people, text, labels, watermark"
} | ConvertTo-Json

$utf8 = [System.Text.Encoding]::UTF8
Invoke-RestMethod -Method Patch -Uri "$base/clips/$clip" -ContentType "application/json; charset=utf-8" -Body $utf8.GetBytes($clipPatch) | Out-Null
Write-Host "Clip 3 text updated."
Invoke-RestMethod -Method Patch -Uri "$base/references/$slot" -ContentType "application/json; charset=utf-8" -Body $utf8.GetBytes($refPatch) | Out-Null
Write-Host "Clip 3 first-frame prompt saved (nothing generated)."

$p = Invoke-RestMethod -Uri $base
$c = $p.clips | Where-Object { $_.clip_id -eq $clip }
Write-Host "Start state now: $($c.scene.continuity.required_start_state)"
