# Interview practice

**How would you describe Argus in thirty seconds?**

I trained boosted trees on early transactions, calibrated their scores on a later period and simulated three payment decisions on the last period. At a 50% threshold I caught 53 of 75 frauds. I also estimated what the actions would cost, because missing a large fraud can be more expensive than reviewing a small payment.

**Why can a model with over 99% accuracy be useless here?**

Predicting every payment as legitimate achieves that accuracy while catching zero frauds. Precision tells me how often an alert is correct. Recall tells me how many frauds I catch.

**How does boosting work?**

Each new tree uses gradients of the loss to improve the previous ensemble. A small learning rate limits each tree’s influence.

**Why can ROC-AUC look so much better than average precision?**

Ten false positives barely change the false-positive rate among 56,887 legitimate transactions. They still account for ten of 63 fraud predictions. Precision is sensitive to that difference.

**Why reserve a validation period?**

A calibrator trained on in-sample scores could learn from overconfident predictions. Reserving a separate period gives it unseen scores. Only 57 positives inform that mapping, so I would check it again on more dates.

**Why can two equal risks lead to different actions?**

At 10% risk, allowing a €2 payment costs €0.20 in expectation. At €100 it costs €10 and a €2 review becomes cheaper. I would ask a business team to validate the cost assumptions.

**Is unusual the same as fraudulent?**

No. A rare legitimate purchase can be far from the training mean. The Gaussian calculation treats features as independent and uses one center. Its lower average precision supports keeping it advisory.

**Can you explain a high V14 contribution to a customer?**

I can say it raised the model margin compared with the SHAP baseline. I cannot recover the original business meaning of an anonymized PCA component.

**What would you improve first?**

Request more time periods, label availability dates and measured intervention costs. Backtest across rolling periods and monitor precision, calibration, review volume and latency. The app currently demonstrates single-row inference only.
