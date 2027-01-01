# Comparison with published methods

`sota_compare.py` runs both experiments. Results are saved as it goes. If a job stops, run the same command again and it continues. It needs no earlier checkpoints.

**Status: not yet run on a GPU or on the real photos.** Experiment 1, and Experiment 2 on nuImages and COCO, completed a small CPU test with stand-in photos and a stand-in detector. The Cityscapes option passed checks of its annotation reading only. Run the quick test before any full run.

## Which experiment answers what

| | Experiment 1 (run first) | Experiment 2 |
|---|---|---|
| Question | Does importance allocation beat GeoDiffusion's own foreground weighting, inside GeoDiffusion's own model? | Does importance beat D2iT's entropy rule for token allocation, on three datasets? |
| Model | Official GeoDiffusion nuImages 512 x 512 checkpoint (ICLR 2024), fine-tuned with LoRA | PA-D2iT small, trained from scratch as in `RESULTS.md` |
| Arms | uniform, GeoDiffusion, entropy, importance, GeoDiffusion + importance, and the untouched checkpoint | uniform coarse, random, entropy (D2iT rule), boxes without priorities, importance, uniform fine |
| Data | nuImages: 12,000 training and 1,000 validation images | nuImages, COCO or Cityscapes: up to 6,000 training and 500 validation crops |
| Main measure | People AP50 on generated images | People AP50 on generated images; noise-prediction error is also reported |
| Seeds | 3, paired | 3, paired |

The winner rule is written in the script and must not be changed after seeing results: the image-level 95% interval excludes zero **and** all three seeds agree. The main contrast is importance against GeoDiffusion (Experiment 1) and importance against entropy (Experiment 2). Everything else is secondary.

## 1. Get the data

**nuImages.** Make a free account at https://www.nuscenes.org/download, accept the terms of use, and download the nuImages **samples** archive ("sweeps" are not needed). Unpack it so that this folder exists:

    ~/nuimages/samples/CAM_FRONT/...

The box annotations are downloaded by the script from the GeoDiffusion authors' page.

**COCO** (only for Experiment 2, no account needed): `train2017`, `val2017` and `annotations` from https://cocodataset.org/#download, all inside `~/coco`.

**Cityscapes** (Experiment 2, optional): make a free account at https://www.cityscapes-dataset.com and download `leftImg8bit_trainvaltest.zip` and `gtFine_trainvaltest.zip`. Unpack both into `~/cityscapes`, so that these folders exist:

    ~/cityscapes/leftImg8bit/train/...
    ~/cityscapes/gtFine/train/...

## 2. Install

```bash
git clone https://github.com/MeenakshiRajpurohit/pa-d2it.git ~/pa-d2it
```

```bash
python3 -m venv ~/sota_env
```

```bash
~/sota_env/bin/pip install -r ~/pa-d2it/experiments/requirements.txt
```

## 3. Quick test (always do this first)

Run inside `tmux`, so that it survives a lost connection. Experiments whose data folder is missing are skipped.

```bash
bash ~/pa-d2it/experiments/run_all.sh smoke
```

Every line should say DONE or SKIPPED. Numbers from this test are meaningless.

## 4. Full run

```bash
bash ~/pa-d2it/experiments/run_all.sh full
```

The order is Experiment 1, then Experiment 2 on COCO, nuImages and Cityscapes. Logs are in `~/sota_out/logs`.

If the GPU runs out of memory, put `SOTA_BS=4 SOTA_SAMPLE_BS=4` in front of the command. Decide this before the first full run and keep it the same for all arms.

Before any training, Experiment 1 checks that the released model follows the layouts on your data. It stops if it does not.

To run one experiment alone:

```bash
cd ~/pa-d2it/experiments && EXP=2 SOTA_DATA=coco COCO_ROOT=$HOME/coco ~/sota_env/bin/python sota_compare.py
```

## 5. Results

Each folder inside `~/sota_out` gets a `results_to_share.zip`. The zips contain a few dataset photos, so do not commit them here. Only the number tables belong in this repository.

**Make a backup after every run.** Copy the whole `~/sota_out` folder, which holds the models, to a second private place. Do not delete the first copy until you have opened the second one.

## Cityscapes numbers: old and new

The Cityscapes run here rebuilds the crops from the original images. The crops are chosen slightly differently from the original ones (each is centred near a randomly chosen person), so the errors will not equal the tables in `RESULTS.md`. Do not mix old and new numbers in one table. It has six allocations; the block and scatter arms of the original study are not included.

## How to describe the baselines

- **GeoDiffusion**: the official checkpoint, and the authors' released loss setting (weight 2, area exponent 0.2, normalised, doubled for truck, bicycle and motorcycle). It is fine-tuned here with LoRA for a short run, so it is not a reproduction of their full training.
- **D2iT**: its published entropy formula, run inside the PA-D2iT model at a fixed budget. The authors' code had not been released when this was written, so say "D2iT rule, our implementation". D2iT uses fixed entropy thresholds; here every image gets the same number of fine tokens so that the arms cost the same.
- **Boxes without priorities**: the idea of box-guided allocation from Foveated Diffusion, not that method itself.
- AP here uses a COCO-trained Faster R-CNN on 1,000 images. Published tables use a Mask R-CNN trained on nuImages and 14,772 images. **Do not put these AP values next to published ones in one table.** The KID values are also only for comparing arms within this run.
