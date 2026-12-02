# Frozen encoders at unseen hospitals: DINOv2 vs ConvNeXt-T on knee MRI

DS 504/704 Data Mining, team T2 (Ablay Abdimalinov, Dinmukhammed Sagatbekov, Temirlan Yessembayev).

Which frozen image encoder transfers better to knee-MRI sites never seen in training, when the only
labels come from multilingual radiology reports: self-supervised DINOv2 ViT-S/14 or supervised
ConvNeXt-T? Data: RSNA Knee Abnormality Detection (Kaggle, 2026).

```
notebooks/   one notebook per step, in CRISP-DM order, each with its graphs
src/knee/    the code the notebooks run (src/knee/nb/<step>.py)
tests/       unit tests on synthetic data
```

| Notebook | Step |
|---|---|
| 01_data_labels_groups | study table, report-language site groups, labels from three public LLM label tables |
| 02_folds | unseen-site outer folds and site-grouped inner folds |
| 03_image_cache | series choice, orientation, 32 slices at 224 px per plane |
| 04_slice_features | frozen slice features of the three encoders |
| 05_hpo_training | pilot controls; grid over pooling and planes, Bayesian search of six head settings, refit |
| 06_control_vit | the supervised ViT-S/16 control |
| 07_baseline_lightgbm | LightGBM on scanner tags only |
| 08_evaluation | hypothesis tests with intervals, error analysis |
| 09_loop1_schedule | loop 1: 8-epoch schedule |
| 10_loop2_last_blocks | loop 2: train the last encoder blocks, learning-rate search and extension |
| 11_loop3_checks | loop 3: batch size, dropout and slice-count checks |
| 12_hidden_test | offline bundle and the Kaggle submissions |

Every notebook ran on Kaggle with the competition data attached. Cell 1 installs this repository's
code at the commit the run used. The run outputs hold per-study files and stay private on Kaggle
(competition rules): no data, UIDs, labels, predictions or weights are in this repository. The graphs
are drawn from aggregate numbers only.

## Tests

```bash
pip install -e ".[test,models]" pillow torch
python -m pytest -q
```
