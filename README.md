# PreciseRef project page

Static page: `index.html` + `assets/`. No build step.
Preview locally with `python3 -m http.server` in this folder, then open http://localhost:8000.
(Opening `index.html` directly also works, but some browsers block images over `file://`.)

Sections: title → teaser → Overview → Gallery → Method → comparison tables → Citation.

## Figures
| File | Content |
|---|---|
| `assets/teaser.jpg` | teaser figure (2400 px wide) |
| `assets/pipeline.jpg` | Method figure (2400 px wide) |

A missing figure shows its file name in a dashed box, so you can see which slot it belongs to.

## Gallery
Each card is a folder `assets/gallery/<id>/` with three files:

| File | Content |
|---|---|
| `lq.jpg` | low-quality input, upsampled to the output size |
| `ours.jpg` | our result |

- All cards use the same shape: `lq.jpg` / `ours.jpg` are 1024×768 (4:3), Crop LQ and Ours with the same box so the slider lines up.
- Cards and tabs are set at the bottom of `index.html`:
  - `GROUPS` — the tabs, in order (currently CUFED5, WR-SR, Text, Code, Face).
  - `GALLERY` — one entry per card: `{ id:"07", group:"CUFED5", left:"LQ" }`. Cards of one group should be next to each other.
- The card size follows the screen height so the Gallery section fills one screen.
- Images are loaded only for the card on screen and its neighbours.
- **Zoom regions**: numbered magnifier labels on each card open a panel with Reference | LQ | Ours | GT crops. The regions are in `REGIONS` in `index.html` (converted from `gallery-regions.json`), as fractions `[x, y, w, h]`: `t` is the box in lq/ours/gt, `r` the box in `ref_hi.jpg`. Each card folder therefore also needs `gt.jpg` (same crop as lq/ours) and `ref_hi.jpg` (the reference at native resolution; card 10 uses the uncropped reference).
- Crop + resize on macOS (box W×H at X,Y, then 1024×768):
  `sips --cropToHeightWidth H W --cropOffset Y X in.png --out tmp.png && sips -z 768 1024 -s format jpeg -s formatOptions 88 tmp.png --out ours.jpg`

## Tables
Numbers are in `DATA` at the bottom of `index.html` (CUFED5 / WR-SR / VeriRef). Best and second best are marked automatically.

## Notes
- **Code / Bench buttons** link to github.com/2199-rgb/PreciseRef and its latest release (VeriRef benchmark).
- **Venue**: no venue line yet; add one under the title once the paper is accepted.

## Deploy
Live at https://jisihan.org/PreciseRef/ (also reachable via 2199-rgb.github.io/PreciseRef/) — served from the `gh-pages` branch of 2199-rgb/PreciseRef (the code stays on `main`).
To update: commit here, then `git push origin gh-pages`. GitHub rebuilds the site in about a minute.
