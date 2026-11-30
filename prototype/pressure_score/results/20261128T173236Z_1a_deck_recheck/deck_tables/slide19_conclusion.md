Exp 1a — Conclusion

- Available memory (avail) was the strongest single early-warning signal in the first round: it flagged 9 of 28 slowdowns 2 s early, but at a 10.7% false-alarm rate, above the 5% target.
- Combining signals improved overall risk ranking (ROC AUC 0.744 vs 0.526) but raised more false alarms (15.6%) and flagged no more slowdowns than avail alone.
- Sudden pressure left little warning time. Both avail and the original score flagged 0 of 14 Step and Burst events two seconds early.
- The improvement needs independent confirmation. For runs starting at or below 1 GiB of swap, both scores flagged 2 of 6 events. All seven net additional warnings came from runs that started above that limit.

Labels are cut at each run's safety stop (28 onsets in 40 runs).

Optional caption for slide 15 (all signals minus one):
Removing any single signal never lowers early recall; removing compress raises it by 4 onsets. The 11-signal model is overfit, so this chart no longer singles out free.
