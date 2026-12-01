"""On COCO calibration only, compare a global novelty cutoff to a cutoff per predicted class.

Each of four folds hides five known classes. Within each fold the two image halves
take turns supplying thresholds. Both arms use the pilot's p80, area ranking and K=10.
"""
import copy
import numpy as np
import open_world as ow


def cutoffs(bits, predicted, matched):
    if not np.any(matched):
        raise ValueError("need matched calibration proposals to estimate a cutoff")
    pooled = np.percentile(bits[matched], 80)
    offsets = np.zeros(ow.cd.NC)
    for c in np.unique(predicted[matched]):
        values = bits[matched & (predicted == c)]
        # Shrink small samples toward the common cutoff; 32 pseudo-observations fixed before evaluation.
        offsets[c] = len(values) / (32 + len(values)) * (np.percentile(values, 80) - pooled)
    return pooled, offsets


def main():
    cal, memory = ow.Split("cal"), ow.memory_for()
    halves = [cal.ids[::2], cal.ids[1::2]]
    results = {"global": [], "per-class": []}
    for hidden in np.array_split(np.arange(20), 4):
        known = sorted(set(range(20)) - set(hidden))
        lab, bits, saved = cal.bits(ow.restrict(memory, known))
        hit = (cal.best_iou >= 0.5) & np.isin(cal.best_lab, known)
        for h in range(2):
            sp = copy.copy(cal)
            sp.ids = halves[h]
            train_rows = np.isin(cal.rows[:, 0], halves[1-h])
            cutoff, offsets = cutoffs(bits, lab, hit & train_rows)
            for name, novelty in (("global", bits), ("per-class", bits - offsets[lab])):
                labels, scores, k, u = ow.detect(sp, lab, novelty, saved, cutoff, 1.0, "area", 10)
                metrics = ow.metrics(sp, labels, scores, saved, k, u, known, hidden)
                results[name].append([metrics["AP50"], metrics["U-recall"], metrics["A-OSE"], metrics["unk/img"]])
    print("Unweighted mean over four hidden-class folds and two disjoint image halves")
    for name, rows in results.items():
        print(f"{name:>10} AP50 %.2f  U-recall %.2f  A-OSE %.2f  unknown/image %.2f" % tuple(np.mean(rows, axis=0)))


if __name__ == "__main__":
    main()
