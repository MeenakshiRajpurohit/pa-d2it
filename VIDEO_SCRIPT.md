# Demo video — shot list

Target length **3:00–3:30**. Screen recording of `docs/demo.html` with voiceover;
no talking head needed. The beats below come from the script the analysis
notebook printed at the end of Cell 17, expanded into shots.

Record at 1920×1080. Open the demo in a maximised browser window and hide your
bookmarks bar — the page is dark, so a bright browser chrome is the only thing
that will look wrong.

---

### 0:00 — 0:30 · The budget never changes

**On screen.** `docs/index.html`, hero. Let the grain map cycle once through all
five strategies on its own, then click back to `importance`.

**Say.** Every image is cut into a 16×32 grid — 512 cells. Only 128 of them get
high-detail tokens. That's 896 tokens and 26.9 GFLOPs, and it is the same for
every strategy you're about to see. The only thing that changes is *where* the
detail goes.

---

### 0:30 — 1:00 · Flip the signal on a crowded scene

**On screen.** `docs/demo.html`. Pick a crowded crossing from the thumbnail
strip. Toggle `entropy` → `importance` twice, slowly. Let the recall number
redraw.

**Say.** This is what D²iT does — entropy, so the fine cells go to the tree
line and the building façades. Here's the same scene with the layout-derived
importance field. Recall goes from 41% to 90%. Same compute, both times.

---

### 1:00 — 1:30 · The chance line

**On screen.** Click `random`. Point at the recall readout: 25%.

**Say.** Here's the control. Random allocation reaches 25% — and that isn't a
coincidence, 128 out of 512 *is* 25%. Entropy gets 41%. On the specific job of
finding vulnerable road users, D²iT's signal is barely above chance.

---

### 1:30 — 2:00 · The dashboard

**On screen.** Scroll to the win-rate panel at the top of `demo.html`. Let each
bar be readable.

**Say.** Across 500 validation crops and three seeds: we win on VRU recall in
99% of images. On seams and patch count, 100%. On background reconstruction
error, 87%.

---

### 2:00 — 2:30 · Say the part that didn't work

**On screen.** Stay on the dashboard. Point at the VRU-error bar sitting at 44%.

**Say.** And here's the one that didn't work. VRU reconstruction error is a
44% win rate — a coin flip, p of 0.56, smaller than our own noise floor, and the
sign flips between seeds. That is the metric the original hypothesis was written
about, and it did not move. We're not going to claim it.

> Don't skip this beat and don't hedge it. It is the most credible thirty
> seconds in the video.

---

### 2:30 — 3:00 · The reversal

**On screen.** `results/figures/phase2/consolidated-results.png`, panel C.

**Say.** There's a bigger surprise underneath. All five allocation strategies —
including ours — lose to plain uniform coarse, which uses 43% fewer tokens.
Mixed grain sits above *both* homogeneous endpoints, and no capacity curve
allows that. Heterogeneity itself has a cost, and it's larger than anything the
router recovers. What actually predicts background error is fragmentation:
correlation of 0.996 with the number of coarse/fine boundaries.

---

### 3:00 — 3:30 · The artefact

**On screen.** `results/figures/phase2/consolidated-results.png`, panel E — the
faded Phase 1 bars against the solid Phase 2 bars.

**Say.** One last thing. Our first run said entropy beat importance by 13× the
noise floor, consistently, across every seed. It was an artefact. We were
downscaling until pedestrians were smaller than a single latent cell, so a fine
token pointed at one had nothing to resolve. On native-resolution crops the
effect vanishes. We caught it because we measured the noise floor first.

---

## Publishing it

**YouTube or Vimeo — recommended.** No size limit, and the page just embeds it.
Upload as unlisted if you don't want it public, then in `docs/index.html`
replace the `<div class="video">` block with:

```html
<div class="video">
  <iframe src="https://www.youtube.com/embed/VIDEO_ID"
          title="PA-D²iT walkthrough" allowfullscreen></iframe>
</div>
```

**Self-hosted**, if you'd rather the repo be entirely self-contained. Keep the
file under about 25 MB — GitHub warns past 50 MB and hard-rejects at 100 MB, and
Pages serves from the repo, so a large file makes every clone slow.

```bash
ffmpeg -i raw.mov -vcodec libx264 -crf 28 -preset slow \
       -vf scale=1280:-2 -acodec aac -b:a 96k docs/demo-video.mp4
```

`.gitignore` ignores `*.mp4` everywhere *except* `docs/demo-video.mp4`, so that
exact path will commit. Then swap the block for:

```html
<div class="video">
  <video controls preload="metadata"
         poster="assets/generated-scenes.jpg">
    <source src="demo-video.mp4" type="video/mp4">
  </video>
</div>
```

**Too big for either?** Attach it to a
[GitHub Release](https://docs.github.com/en/repositories/releasing-projects-on-github)
— release assets allow up to 2 GB and don't count against repository size — and
link to it from the README.
