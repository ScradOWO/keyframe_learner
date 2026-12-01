"""Report storage versus recognition for the final COCO pilot memory, using calibration only."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import coco_detect as cd
from memory_format import pack, read_patches


def main():
    original = Path(cd.FEATS) / "memory_inc4.bin"
    raw = original.read_bytes()
    _, patches = read_patches(raw)
    samples, labels = [], []
    for kind in ("train_gt", "train_bg"):
        features, rows = cd.read(kind)
        keep = cd.is_cal(rows)
        samples.append(features[keep])
        labels.append(rows[keep, 5].astype(int))
    x, y = cd.normalize(np.concatenate(samples)), np.concatenate(labels)
    obj = y != cd.BG
    reference = None
    print("format  reserve-bg  vectors  file bytes  object-only %  changed labels  obj with bg %  bg %")
    variants = [(p, None, False) for p in ("f32", "f16", "int8")]
    variants += [("int8", per * len(patches), reserve) for per in (8, 4, 1, 0) for reserve in ((False, True) if per else (False,))]
    with TemporaryDirectory() as tmp:
        for precision, budget, reserve in variants:
            path = original
            if precision != "f32":
                path = Path(tmp) / "packed.bin"
                path.write_bytes(pack(raw, precision, budget, reserve))
            model = cd.load_memory(path)
            costs, bg = cd.class_bits(model, x)
            pred = costs.argmin(1)
            if reference is None:
                reference = pred.copy()
            all_pred = np.column_stack((costs, bg)).argmin(1)
            _, actual = read_patches(path.read_bytes())
            print(f"{precision:>5} {str(reserve):>10} {sum(len(p[-1]) for p in actual):8} {path.stat().st_size:11} "
                  f"{100*np.mean(pred[obj] == y[obj]):14.2f} {np.sum(pred[obj] != reference[obj]):15} "
                  f"{100*np.mean(all_pred[obj] == y[obj]):14.2f} {100*np.mean(all_pred[~obj] == y[~obj]):6.2f}")


if __name__ == "__main__":
    main()
