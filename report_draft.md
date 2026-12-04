# Deep Network on Real Data: sklearn digits

## R1. Dataset

I use `sklearn.load_digits`: 1,797 grayscale 8×8 images of handwritten digits, flattened to 64 features and scaled to [0, 1]. **Structure:** feature *i* is the pixel at row *i* // 8, column *i* % 8, so neighbouring columns are horizontally adjacent pixels and columns 8 apart are vertically adjacent. The task is 10-class classification and the metric is accuracy. Classes are balanced (104–110 per class in training). The stratified split (seed 0) is 1,078 train / 359 validation / 360 test (60/20/20). Olivetti and LFW could not be downloaded in my environment, so this is the brief's minimum dataset and the margins are thin.

## R2. Baselines

All three use the same split, flattened features, and are selected on validation accuracy.

| Model | Setting | Val acc |
|---|---|---|
| Majority class | n/a | 0.1003 |
| HistGradientBoosting | lr 0.1, 8 leaves, L2 0 (18-config grid) | 0.9777 |
| Logistic regression | C = 10 (grid 0.01–100) | 0.9805 |

**The number to beat is 0.9805.** The best three HGB configurations tie, so tuning gains are within noise, and a one-image difference on validation is 0.28 points. A linear model beating boosting already hints that digits are nearly linearly separable, which limits how much any network can add.

## R3. Dense network

The MLP is 64 → 128 → 64 → 10 with ReLU (17,226 parameters), trained with Adam (batch 64) using early stopping on validation loss with patience 20 and best-weight restoration. The test set is not touched until R4. I swept the learning rate on a log ladder (1e-4 to 1e-1), first without regularisation, then with dropout 0.3, **re-tuning the learning rate after adding it**.

| lr | plain: epoch / val loss / acc | dropout 0.3: epoch / val loss / acc |
|---|---|---|
| 1e-4 | 298 / 0.0960 / 0.9694 | 298 / 0.1157 / 0.9610 |
| 3e-4 | 239 / 0.0713 / 0.9777 | 251 / 0.0554 / 0.9777 |
| 1e-3 | 70 / 0.0658 / 0.9833 | 119 / 0.0345 / 0.9944 |
| 3e-3 | 70 / 0.0680 / 0.9889 | **80 / 0.0323 / 0.9833** |
| 1e-2 | 17 / 0.0592 / 0.9861 | 15 / 0.0492 / 0.9861 |
| 3e-2 | 138 / 0.0441 / 0.9749 | 37 / 0.0772 / 0.9805 |
| 1e-1 | 9 / 0.1918 / 0.9443 | 13 / 0.7543 / 0.7354 |

Selection is by validation loss, which is less noisy than accuracy on 359 images. **Chosen: dropout 0.3, lr 0.003, best epoch 80, val loss 0.0323, val acc 0.9833.** Adding dropout moved the best learning rate from 0.03 to 0.003 and cut the best validation loss from 0.0441 to 0.0323. The 1e-4 rows stop near the 300-epoch cap and are undertrained. The dense network's 0.9833 is level with logistic regression (0.9805; a one-image gap), so on validation it does not clearly beat the baselines.

## R4. Structure-aware network

The second network is a CNN: two 3×3 convolutions (16 then 32 filters, padding 1) with ReLU, 2×2 max-pooling, dropout 0.3 and a linear layer (9,930 parameters). **What it assumes:** a convolution assumes locality (a pixel's meaning depends mostly on its neighbours) and weight sharing (the same small filter detects the same pattern wherever it appears). Both are plausible for digits, because strokes are continuous and one to two pixels wide, so edges and corners are visible inside a 3×3 patch, and the same stroke segment occurs at different positions for different writers. Each filter is 9 weights reused at all 64 positions, and max-pooling adds tolerance to a one-pixel shift.

The test set was read once per model. All models use seeds 0, 1 and 2.

| Model | Test acc (mean ± sd) | Test errors per seed |
|---|---|---|
| Majority | n/a | n/a |
| Logistic regression | 0.9694 ± 0.0000 | 11, 11, 11 |
| HGB | 0.9741 ± 0.0080 | 6, 11, 11 |
| MLP | 0.9769 ± 0.0016 | 9, 8, 8 |
| **CNN** | **0.9861 ± 0.0056** | 7, 5, 3 |

The CNN beat the MLP by 0.92 points and boosting by 1.20 points (about 3 and 4 images of 360).

## R5. Making it train

**First loss vs ln 10 = 2.3026.** The first minibatch loss was 2.3121 (MLP) and 2.3112 (CNN). Averaged over five seeds the initial training loss was 2.3078 and 2.3083, so both start near the uniform-prediction value.

**Learning-rate sweeps.** The MLP sweep is in R3. CNN with dropout 0.3:

| lr | epoch | val loss | val acc |
|---|---|---|---|
| 1e-4 | 295 | 0.0537 | 0.9805 |
| 3e-4 | 195 | 0.0333 | 0.9861 |
| 1e-3 | 140 | 0.0187 | 0.9916 |
| 3e-3 | 29 | 0.0198 | 0.9944 |
| 1e-2 | 21 | 0.0187 | 0.9916 |
| **3e-2** | **11** | **0.0142** | **0.9944** |
| 1e-1 | 41 | 0.1399 | 0.9694 |

The CNN is insensitive to the learning rate between 1e-3 and 3e-2. The winner stopped at epoch 11, so it is partly a lucky early stop.

**Overfit twenty rows** (no dropout, full batch, Adam lr 1e-2): the MLP reached 100% training accuracy at step 13 and the CNN at step 9, both with loss 0.00000 at step 500.

**Parameters** (1,078 training rows):

| Model | Parameters | Per training row |
|---|---|---|
| Logistic regression | 650 | 0.60 |
| HGB | 13,136 tree nodes | 12.19 |
| MLP | 17,226 | 15.98 |
| CNN | 9,930 | 9.21 |

HGB counts tree nodes, which are not comparable to weights.

## R6. Explanation

**Did the CNN beat boosting?** Yes, by 1.20 points (0.9861 vs 0.9741, about 4 of 360 images), but the margin is not statistically established and my ablation does not support attributing it to spatial structure.

**Expected mechanism.** The first CNN layer has 16 filters of 9 weights, each applied at all 64 positions, so 144 weights produce 1,024 outputs and every unit sees a 3×3 neighbourhood (5×5 after two layers). The MLP's first layer has 8,192 independent weights and must learn a stroke detector separately at each position from 1,078 rows. A tree splits on one pixel at a time, so a stroke needs a chain of splits, and the same stroke shifted by one pixel needs a different chain. Logistic regression keeps one fixed template per class.

**What the ablation showed.** I applied one fixed random permutation to the 64 pixel positions and retrained everything. That destroys locality but keeps the parameter count and weight sharing. If structure explained the win, the CNN should fall to the MLP's level. It did not: the CNN's accuracy changed by only about −0.3 points (about one image) and its lead over the MLP and over HGB stayed positive (R9). **[[replace with your R9 numbers]]** So "locality explains the CNN's advantage" is not supported here.

**Diagnosis (hypotheses, not tested).** (1) *Noise:* the gaps are 2–4 images, while the seed sd is about 1.5 images for the CNN and 3 for HGB, and HGB beat the CNN on seed 0. (2) *Weight sharing as a regulariser:* even on scrambled pixels a convolution ties 9 weights across 64 positions, and the CNN has 9.2 parameters per row against the MLP's 16.0, which lowers variance on 1,078 rows without needing meaningful neighbourhoods. A width-matched MLP or a more heavily regularised one would test this. (3) *Little for locality to add:* 8×8 digits are centred and a linear model already reaches 96.9%, so a 3×3 filter covers 14% of the image and strokes barely shift.

**Conclusion.** The CNN is modestly better here, but this dataset cannot show that structure is the reason. A larger image set (Olivetti, LFW) is the right next test.

## R7. Error analysis and calibration

The best model is the CNN seed with the highest validation accuracy (chosen on validation, not test): **[[seed 1, test accuracy 0.9861, 5 errors of 360]]**.

**Per-class recall:** **[[0, 5, 6, 7, 9 at 1.000; 1, 2, 3, 4, 8 at 0.971–0.973 (one miss each)]]**. The confusion matrix is in `artifacts/tables.txt`. **Most-confused classes:** with only five errors, no pair repeats within one seed, so I pooled errors across the three CNN seeds: **[[1 ↔ 8 (4 errors), then 5 ↔ 6 and 3 ↔ 7 (2 each)]]**.

**Calibration** (top-class confidence, 360 test images): **[[0.5–0.7: n 2, mean conf 0.598, acc 0.500; 0.7–0.9: n 3, 0.822, 0.667; 0.9–0.99: n 5, 0.966, 0.600; 0.99–0.999: n 8, 0.996, 1.000; ≥ 0.999: n 342, 1.000, 0.997; ECE 0.0098; NLL 0.0654]]**. **Errors above 99% confidence: [[1 of 350 predictions]]**. The probabilities are useful beyond argmax as a rejection signal (**[[four of the five errors fell below 0.97 confidence]]**), but slightly overconfident between 0.7 and 0.99, and with so few errors each bin rests on a handful of images.

## R8. Reproducibility

**Seeds:** split `random_state` 0; networks and HGB seeds 0, 1, 2 (Python, NumPy, PyTorch via one function, plus a seeded shuffle generator); LR sweeps and the overfit test seed 0; initial-loss check seeds 0–4. Versions: torch 2.14.1+cpu, scikit-learn 1.6.1, numpy 2.4.6.

**Round trip:** the saved `state_dict` of the best CNN, loaded into a fresh model, gave identical predictions (maximum probability difference 0.0). Retraining the same seed also reproduced the same best epoch and predictions on this CPU.

**Headline comparison, three seeds:**

| Comparison | Mean margin | Sd of paired differences | Per-seed difference (images) |
|---|---|---|---|
| CNN − HGB | 1.20 pts | 1.31 | −1, +6, +8 |
| CNN − MLP | 0.93 pts | 0.42 | +2, +3, +5 |
| CNN − logistic regression | 1.67 pts | 0.56 | +4, +6, +8 |

**Is the R6 margin larger than the spread?** The margin over boosting (1.20 points) exceeds each model's own seed sd (CNN 0.56, HGB 0.80) but not the sd of the paired differences (1.31), and HGB won on one seed, so it is not established. The margins over the MLP and logistic regression exceed the spread. Seeds vary only initialisation, shuffling and dropout; the split is fixed, so true uncertainty is larger, and three seeds give a very rough sd.

## R9. Stretch: pixel-shuffle ablation

I applied one fixed random permutation of the 64 pixel positions (seed 123) to train, validation and test, retrained both networks with the learning rate re-tuned on the shuffled validation set, and refit both baselines. Boosting and logistic regression should be unaffected, which makes them a control. Test accuracy over three seeds: **[[replace with your run]]**

| Model | Original | Shuffled | Change (pts) |
|---|---|---|---|
| Logistic regression | 0.9694 ± 0.0000 | 0.9694 ± 0.0000 | 0.00 |
| HGB | 0.9741 ± 0.0080 | 0.9731 ± 0.0064 | −0.09 |
| MLP | 0.9769 ± 0.0016 | 0.9769 ± 0.0089 | 0.00 |
| CNN | 0.9852 ± 0.0042 | 0.9824 ± 0.0042 | −0.28 |

The control behaved as expected (the two baselines barely moved). The CNN did **not** lose its advantage: its lead over the MLP went from 0.83 to 0.56 points and over HGB from 1.11 to 0.93, changes of one image or less. The prediction that shuffling would erase the structure-aware advantage failed on this dataset, which is why R6 withholds a structural explanation. The shuffled models' test scores are a separate experiment: nothing was tuned on test, but it is a second use of the test set.

## Note on what I could not do

Olivetti and LFW could not be downloaded in my environment, so I used `load_digits`, the brief's minimum, and the ablation could not be repeated on a larger image set where locality matters more. I did not run a width-matched or more heavily regularised MLP, so R6's weight-sharing hypothesis is untested. The Week 13 Day 5 checklist was not available to me, so the model package (`model_package/`: weights, `predict.py`, `model_card.md`) follows my own checklist of input format, architecture, training settings, metrics, calibration, versions and limits. Results come from three seeds on one fixed split, so the margins are indicative, not conclusive.
