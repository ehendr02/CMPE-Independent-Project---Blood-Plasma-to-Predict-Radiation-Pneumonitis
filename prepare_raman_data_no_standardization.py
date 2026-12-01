"""Prepare a patient-level 70/10/20 split for kazemzadeh_resnet_only.py.

Input CSV: column 2 = patient ID, column 6 = RP label,
           columns 7 onward = Raman intensity values.

Outputs:
    patient_split.npz: X_train, y_train, X_val, y_val (for model training)
    heldout_test.npz: X_test, y_test, patient_ids (for ONE final test)
    standardization.npz: mu, sigma (train-only normalization parameters)

Requires: pip install numpy pandas
"""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd


def prepare(csv_path: Path, out_dir: Path, seed: int = 1) -> None:
    data = pd.read_csv(csv_path, low_memory=False)

    # MATLAB: spectra = table2array(data(:, 7:end));
    spectra = data.iloc[:, 6:].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float32)
    if spectra.shape[1] != 882:
        raise ValueError(f"Expected 882 Raman points (CSV columns 7+); got {spectra.shape[1]}. "
                         "If correct, run the ResNet with --n-points set to that value.")
    if not np.isfinite(spectra).all():
        raise ValueError("Spectra contain NaN/inf. Clean the input before training.")

    # MATLAB: RPLabels = data{:, 6} == "RP2+";
    raw_labels = data.iloc[:, 5].astype("string").str.strip()
    if raw_labels.isna().any():
        raise ValueError("Some RP labels are missing in CSV column 6.")
    labels = raw_labels.eq("RP2+").to_numpy(dtype=np.int64)

    # MATLAB: PTIDs = data{:, 2};
    raw_ids = data.iloc[:, 1].astype("string").str.strip()
    if raw_ids.isna().any() or raw_ids.eq("").any():
        raise ValueError("Some patient IDs are missing in CSV column 2.")
    patient_ids = raw_ids.to_numpy(dtype=str)

    # Patient-level class stratification requires one RP label per patient.
    # The original MATLAB approach could leak patients if the same ID
    # occurs in both RP2_PTS and RP0_PTS.
    patients, inverse = np.unique(patient_ids, return_inverse=True)
    patient_labels = np.zeros(len(patients), dtype=np.int64)
    mixed = []
    for i, patient in enumerate(patients):
        classes = np.unique(labels[inverse == i])
        if len(classes) != 1:
            mixed.append(patient)
        else:
            patient_labels[i] = classes[0]
    if mixed:
        raise ValueError(
            f"{len(mixed)} patient(s) have spectra from BOTH classes, e.g. {mixed[:5]}. "
            "The original MATLAB method may put such patients in both sets. "
            "Do not use class-stratified patient splitting until those labels are checked; "
            "a GroupShuffleSplit-type patient-only split is appropriate for mixed-label patients."
        )

    rng = np.random.default_rng(seed)
    patient_class = dict(zip(patients, patient_labels))

    def split_by_patient_class(candidates, train_fraction):
        """Split ID groups within each class, preserving patient separation."""
        left, right = [], []
        for cls in (0, 1):
            cls_ids = np.array([p for p in candidates if patient_class[p] == cls])
            if len(cls_ids) < 2:
                raise ValueError(f"Class {cls} has only {len(cls_ids)} patient(s) "
                                 "in a split; cannot maintain stratification.")
            cls_ids = rng.permutation(cls_ids)
            n_left = int(np.floor(train_fraction * len(cls_ids) + 0.5))
            if not 1 <= n_left < len(cls_ids):
                raise ValueError(f"Not enough class-{cls} patients for the requested split. "
                                 "Consider fewer splits or group cross-validation.")
            left.extend(cls_ids[:n_left])
            right.extend(cls_ids[n_left:])
        return np.array(left), np.array(right)

    # 80% of patients for train+validation; 20% held out for testing.
    trainval_ids, test_ids = split_by_patient_class(patients, 0.80)
    # 12.5% of the 80% = ~10% overall (70% train / 10% val / 20% test).
    train_ids, val_ids = split_by_patient_class(trainval_ids, 0.875)

    train_mask = np.isin(patient_ids, train_ids)
    val_mask = np.isin(patient_ids, val_ids)
    test_mask = np.isin(patient_ids, test_ids)
    assert np.all(train_mask.astype(int) + val_mask.astype(int) + test_mask.astype(int) == 1)
    assert not (set(train_ids) & set(val_ids) or set(train_ids) & set(test_ids)
                or set(val_ids) & set(test_ids))

    # No standardization: use original Raman intensities
    x_train = spectra[train_mask].copy()
    x_val = spectra[val_mask].copy()
    x_test = spectra[test_mask].copy()

    y_train = labels[train_mask]
    y_val = labels[val_mask]
    y_test = labels[test_mask]

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "patient_split.npz",
                        X_train=x_train, y_train=y_train,
                        X_val=x_val, y_val=y_val)
    np.savez_compressed(out_dir / "heldout_test.npz",
                        X_test=x_test, y_test=y_test,
                        patient_ids=patient_ids[test_mask])

    print(f"Raman points/spectrum: {spectra.shape[1]}")
    print(f"Total: {len(spectra)} spectra from {len(patients)} patients")
    for name, mask, ids in (("Train", train_mask, train_ids),
                            ("Validation", val_mask, val_ids),
                            ("Test", test_mask, test_ids)):
        count = np.bincount(labels[mask], minlength=2)
        print(f"{name:>10}: {mask.sum():>5} spectra, {len(ids):>3} patients, "
              f"Not RP2+={count[0]}, RP2+={count[1]}")
    print(f"\nSaved files in: {out_dir}")
    print("patient_split.npz is used by --data to train and validate the model.")
    print("heldout_test.npz remains untouched until final evaluation.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=Path(
        r"C:\Users\ehendr02\Desktop\CMPE 401\Spectra_With_Metadata_Clean_Including_Location_975Corrected.csv"))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    prepare(
    args.csv,
    args.out or Path(__file__).resolve().parent / "no_standardization",
    args.seed
)
    
if __name__ == "__main__":
    main()
