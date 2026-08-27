# Getting this on GitHub

Everything is built and already committed to a local git repo. What's left is
creating the remote, pushing, and turning on Pages. About ten minutes.

---

## 1 · Replace the placeholders

Four files contain `YOUR-USERNAME`, 24 times between them. Replace it with your actual GitHub username
before you push:

```bash
grep -rl 'YOUR-USERNAME' . --exclude-dir=.git | xargs sed -i 's/YOUR-USERNAME/jainishpatel/g'
```

On macOS, `sed` needs an explicit empty backup suffix:

```bash
grep -rl 'YOUR-USERNAME' . --exclude-dir=.git | xargs sed -i '' 's/YOUR-USERNAME/jainishpatel/g'
```

Then check nothing is left:

```bash
grep -rn 'YOUR-USERNAME' . --exclude-dir=.git
```

If you name the repo something other than `pa-d2it`, update the URLs too. Two
people are on this project — whoever's account hosts it, add the other as a
collaborator under **Settings → Collaborators**, or create it under an
organisation you both belong to.

## 2 · Create the repository

**With the GitHub CLI**, which also pushes:

```bash
gh repo create pa-d2it --public --source=. --remote=origin --push
```

**Without it:** create an empty repo at
[github.com/new](https://github.com/new) named `pa-d2it` — no README, no
`.gitignore`, no license, since this repo already has all three — then:

```bash
git remote add origin https://github.com/YOUR-USERNAME/pa-d2it.git
git branch -M main
git push -u origin main
```

If you're pushing over HTTPS, GitHub wants a
[personal access token](https://github.com/settings/tokens), not your password.
Or use SSH: `git@github.com:YOUR-USERNAME/pa-d2it.git`.

## 3 · Turn on GitHub Pages

**Settings → Pages → Build and deployment**

- Source: **Deploy from a branch**
- Branch: **main**, folder: **`/docs`**
- Save.

First build takes a minute or two. Then:

| | |
|---|---|
| Landing page | `https://YOUR-USERNAME.github.io/pa-d2it/` |
| Allocation explorer | `https://YOUR-USERNAME.github.io/pa-d2it/demo.html` |
| Earlier version | `https://YOUR-USERNAME.github.io/pa-d2it/demo-v1.html` |

Paste the landing page URL into the repo's **About** box (the gear icon at the
top right of the repo home page) so it appears next to the description. While
you're there, add topics: `diffusion-models`, `diffusion-transformer`,
`autonomous-driving`, `adaptive-computation`, `cityscapes`.

## 4 · Add the video

You don't have one yet, so the landing page shows a labelled empty slot.
[`docs/VIDEO_SCRIPT.md`](docs/VIDEO_SCRIPT.md) has the shot list, the narration,
and the exact HTML to paste in for each hosting option.

Short version: **YouTube unlisted is the easy path** — no size limit, one line
to embed. Self-hosting works too if you keep the file under ~25 MB;
`.gitignore` already whitelists `docs/demo-video.mp4` for exactly that.

## 5 · Optional, but worth it

**Publish the checkpoints as a Release.** The EMA weights are 323 MB each, which
is too big for git but fine as a release asset (2 GB limit, and they don't count
against repo size):

```bash
gh release create v1.0 \
  --title "PA-D²iT v1.0" \
  --notes "Phase 2 EMA checkpoints, 7 arms × 3 seeds at 6k steps." \
  path/to/*.pt
```

**Pin it to your profile.** Your GitHub profile has six pin slots — this is a
better use of one than any coursework repo.

---

## What's in the repo

| | |
|---|---|
| `README.md` | the project, the method, the honest results |
| `RESULTS.md` | every table, with the null results kept in |
| `notebooks/` | four Colab notebooks, outputs intact, small enough to render |
| `docs/` | Pages site: landing page, both demos, video script |
| `results/figures/` | 38 full-resolution figures, indexed in `manifest.json` |
| `results/tables/` | the tables as CSV |
| `proposal/` | essay and both slide decks |

**Not** in the repo, deliberately:

- **Cityscapes.** It isn't redistributable. The notebooks rebuild every derived
  cache from the two official archives.
- **Checkpoints.** 323 MB each. Use a Release.
- **`W9S1_SU26.ipynb`** — the MLP / BERT homework notebook that was in the upload
  folder. It's unrelated coursework and would confuse anyone landing here. If you
  do want it public, give it its own repo.

## Keeping it current

```bash
git add -A
git commit -m "Add downstream detector mAP results"
git push
```

Pages redeploys on every push to `main` within a minute or so. If the demo looks
stale in your browser afterwards, it's the cache — hard-reload with
<kbd>Cmd/Ctrl</kbd> + <kbd>Shift</kbd> + <kbd>R</kbd>.
