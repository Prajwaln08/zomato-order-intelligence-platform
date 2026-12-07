# Part B Stage 3: Neural-network challenger

Produced by `PYTHONPATH=. python scripts/partB_neural.py`. Sections between `AUTO` markers are written by the script; the prose around them is the analysis.

**Protocol**

- **Inputs:** the network uses the same training and test files and the same fitted Stage 2 preprocessing: `models/cancel_pipeline.joblib` without its final model step, which gives 30 dense float32 columns.
- **Validation:** 20% of the training set is held out (stratified, seed 42) for early stopping and for the MLP's cost threshold.
- **Test set:** used only for the final comparison.
- **Reproducibility:** seeds are fixed (`torch.manual_seed(42)` and a seeded DataLoader generator), the run is CPU-only with one thread, and it repeats exactly.

## 17. Architecture and parameter count

`src/neural.py` defines `CancelMLP(nn.Module)`:

- **Hidden layers:** each hidden linear layer is followed by batch normalisation and then ReLU (batch normalisation comes before the activation).
- **Output layer:** a single logit, with neither batch normalisation nor ReLU after it.
- **Initialisation:** the linear weights use He (Kaiming normal) initialisation for ReLU, and the biases start at zero.

<!-- AUTO:architecture -->
```text
CancelMLP(
  (net): Sequential(
    (0): Linear(in_features=30, out_features=64, bias=True)
    (1): BatchNorm1d(64, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)
    (2): ReLU()
    (3): Linear(in_features=64, out_features=32, bias=True)
    (4): BatchNorm1d(32, eps=1e-05, momentum=0.1, affine=True, bias=True, track_running_stats=True)
    (5): ReLU()
    (6): Linear(in_features=32, out_features=1, bias=True)
  )
)
```

| layer | parameters |
|---|---|
| Linear 30 → 64 | 30 × 64 + 64 = 1984 |
| BatchNorm 64 (γ, β) | 2 × 64 = 128 |
| Linear 64 → 32 | 64 × 32 + 32 = 2080 |
| BatchNorm 32 (γ, β) | 2 × 32 = 64 |
| Linear 32 → 1 | 32 × 1 + 1 = 33 |

Total by formula **4289**; `sum(p.numel() for p in model.parameters())` = **4289** (asserted equal). Batch-norm running mean and variance are buffers, not trained parameters, so neither count includes them.
<!-- /AUTO:architecture -->

## 18–20. Loss, training loop, scheduler and early stopping

**Loss.** `BCEWithLogitsLoss` (sigmoid and binary cross-entropy in one numerically stable step). `pos_weight` is set to negatives / positives in the training part, about 14, so each cancelled order weighs as much as about 14 completed orders and the two classes carry roughly equal total weight in the loss.

**Optimiser.** Adam, learning rate 1e-3.

**Training loop.** Mini-batches of 256 with shuffling. Each batch runs the five steps in order: zero the gradients, forward pass, loss, backward pass, optimiser step. Evaluation runs under `torch.no_grad()` with the model in `eval()` mode, so batch normalisation uses its running statistics rather than those of the evaluated batch.

**Scheduler and early stopping.** `ReduceLROnPlateau` halves the learning rate when the validation PR-AUC has not improved for 3 epochs. Training stops after 8 epochs without improvement, with a cap of 60 epochs. The best weights, by validation PR-AUC, are kept.

<!-- AUTO:training -->
| epoch | train_loss | val_pr_auc | lr | best |
|---|---|---|---|---|
| 1 | 1.348601 | 0.135392 | 0.001 | * |
| 2 | 1.188538 | 0.180363 | 0.001 | * |
| 3 | 1.11531 | 0.229911 | 0.001 | * |
| 4 | 1.071945 | 0.261733 | 0.001 | * |
| 5 | 1.043839 | 0.278509 | 0.001 | * |
| 6 | 1.013461 | 0.303537 | 0.001 | * |
| 7 | 0.992595 | 0.308723 | 0.001 | * |
| 8 | 0.971618 | 0.315459 | 0.001 | * |
| 9 | 0.957487 | 0.314955 | 0.001 |  |
| 10 | 0.943481 | 0.32387 | 0.001 | * |
| 11 | 0.933576 | 0.325094 | 0.001 | * |
| 12 | 0.921361 | 0.322916 | 0.001 |  |
| 13 | 0.899935 | 0.320625 | 0.001 |  |
| 14 | 0.894202 | 0.323648 | 0.001 |  |
| 15 | 0.878963 | 0.324199 | 0.001 |  |
| 16 | 0.870554 | 0.319134 | 0.0005 |  |
| 17 | 0.860121 | 0.317234 | 0.0005 |  |
| 18 | 0.85301 | 0.310971 | 0.0005 |  |
| 19 | 0.848977 | 0.318422 | 0.0005 |  |

Best epoch **11** (validation PR-AUC **0.3251**, marked *). Early stopping triggered after epoch **19** (8 epochs without improvement). The `lr` column is the learning rate used in that epoch (`optimizer.param_groups[0]["lr"]`).

Checkpoint: best weights saved to `models/cancel_mlp.pt`, reloaded into a freshly constructed model in eval mode; maximum absolute difference of the validation logits **0.00e+00** (asserted < 1e-6).
<!-- /AUTO:training -->

**Reading the epoch table.**

- **Training loss** falls throughout.
- **Validation PR-AUC** rises quickly for about ten epochs, then flattens.
- **Scheduler:** after the plateau the scheduler halves the learning rate, visible in the `lr` column.
- **Early stopping:** the extra epochs at the lower rate do not beat the best epoch, so training stops early. From that point the network was starting to fit the training part rather than improve on new orders.

## 21. Test-set comparison with the Stage 2 model

Each model uses its own cost-based threshold, chosen without the test set.

- **Stage 2 logistic regression:** threshold from its training out-of-fold sweep.
- **MLP:** threshold from the same INR 120 / INR 15 sweep on its validation predictions.

The MLP's threshold is much higher because `pos_weight` inflates its probabilities. Its outputs are therefore a ranking score rather than a calibrated cancellation rate.

<!-- AUTO:compare -->
| model | threshold | threshold_source | pr_auc | recall | precision | flagged | cost_per_1000_INR |
|---|---|---|---|---|---|---|---|
| Stage 2 logistic regression | 0.13 | training OOF cost sweep | 0.3447 | 0.5159 | 0.2485 | 326 | 5,349.0803 |
| MLP challenger | 0.62 | validation cost sweep | 0.3228 | 0.535 | 0.1927 | 436 | 5,869.5652 |

Trainable parameters: logistic regression 31 vs MLP 4289.
<!-- /AUTO:compare -->

### Recommendation

Serve the Stage 2 logistic regression and keep the MLP as a reported challenger.

- **Accuracy and cost.** On the same test orders the logistic regression has the higher PR-AUC (0.345 against 0.323) and higher precision, and it costs about INR 520 less per 1,000 orders. The MLP's slightly higher recall comes from flagging more orders, many of them false alarms.
- **Interpretability.** The logistic regression has 31 parameters, each a readable log-odds effect, and its probabilities are calibrated. The MLP has 4,289 parameters and needs post-hoc tools such as SHAP to explain a decision.
- **Operating cost.** The logistic regression is a 3.5 KB scikit-learn file served in the same pipeline as the ETA model. The MLP adds a PyTorch dependency, a larger container and a second code path.

The risk signal is close to additive, so extra capacity buys nothing here. Revisit if non-linear inputs are added.
