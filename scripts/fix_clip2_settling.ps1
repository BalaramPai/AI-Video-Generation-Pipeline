# Applies the Clip 2 (settling tank) text and reference-prompt fixes through the
# running studio's API. Makes NO paid calls: it only edits text and saves a prompt.
# Usage (studio must be running):  .\scripts\fix_clip2_settling.ps1
$base = "http://127.0.0.1:8765/api/projects/proj_e01ed98522"
$clip = "clip_1d5536a5"
$slot = "ref_f7e06217"

$clipPatch = @{
  visual_description = "Side cutaway of a long concrete settling tank filled with murky grey-brown water; small dark particles drift slowly down through the water onto a thin sludge layer, while the water near the surface clears and spills over the outlet weir."
  action             = "Murky wastewater flows gently from the inlet pipe into the tank; suspended particles sink slowly and individually through the water to the floor, the sludge layer thickens gradually, and the upper water turns visibly clearer before spilling over the weir."
  negative_prompt    = "people, text, labels, logos, foam, mud or sludge pouring from the pipe, solid clumps falling from above, solids rising"
  visual_continuity  = "Same paved grey plant yard and overcast sky as the screening scene; water starts murky and becomes clearer near the surface; same concrete and steel materials."
} | ConvertTo-Json

$refPatch = @{
  prompt_override = "Side cutaway of a long rectangular concrete primary settling tank at a municipal wastewater treatment plant, front wall cut away to show the inside. The tank is filled with cloudy, murky grey-brown wastewater, with many small dark suspended particles spread evenly through the full depth of the water. Only a thin dark sludge layer covers the tank floor. A steel inlet pipe on the left gently pours murky grey-brown water, not mud, into the tank just below the surface. At the far right, a steel V-notch outlet weir with a thin film of slightly clearer water spilling over it. Grey concrete and galvanised steel, soft overcast daylight, paved grey plant yard and overcast sky in the background, photorealistic industrial look. No people, no text, no labels."
  negative_prompt_override = "thick sludge bed, clear water, mud pouring from pipe, people, text, labels, watermark"
} | ConvertTo-Json

$utf8 = [System.Text.Encoding]::UTF8
Invoke-RestMethod -Method Patch -Uri "$base/clips/$clip" -ContentType "application/json; charset=utf-8" -Body $utf8.GetBytes($clipPatch) | Out-Null
Write-Host "Clip 2 text updated."
Invoke-RestMethod -Method Patch -Uri "$base/references/$slot" -ContentType "application/json; charset=utf-8" -Body $utf8.GetBytes($refPatch) | Out-Null
Write-Host "Clip 2 first-frame prompt saved (nothing generated)."

$p = Invoke-RestMethod -Uri $base
$c = $p.clips | Where-Object { $_.clip_id -eq $clip }
Write-Host "Action now: $($c.scene.action)"
