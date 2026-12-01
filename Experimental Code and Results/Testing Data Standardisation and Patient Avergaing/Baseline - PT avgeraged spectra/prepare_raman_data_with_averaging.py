
"""Prepare patient-averaged Raman spectra for ResNet CNN.

CSV:
    Column 2 = patient ID
    Column 6 = RP label
    Columns 7+ = Raman intensities (882 points)

Each patient's spectra are averaged into ONE spectrum.

Outputs:
    patient_split.npz
    heldout_test.npz
    standardization.npz
    patient_averaged_spectra.csv

Requires: numpy, pandas
"""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd


def prepare(csv_path: Path, out_dir: Path, seed: int = 1):

    data = pd.read_csv(csv_path, low_memory=False)

    # ------------------------------------------
    # 1. LOAD SPECTRA, LABELS AND PATIENT IDs
    # ------------------------------------------

    spectra = data.iloc[:, 6:].apply(
        pd.to_numeric, errors="raise"
    ).to_numpy(dtype=np.float32)

    if spectra.shape[1] != 882:
        raise ValueError(
            f"Expected 882 Raman points, got {spectra.shape[1]}"
        )

    if not np.isfinite(spectra).all():
        raise ValueError("Spectra contain NaN or infinity.")

    raw_labels = data.iloc[:, 5].astype("string").str.strip()

    if raw_labels.isna().any():
        raise ValueError("Missing RP labels.")

    labels = raw_labels.eq("RP2+").to_numpy(dtype=np.int64)

    raw_ids = data.iloc[:, 1].astype("string").str.strip()

    if raw_ids.isna().any() or raw_ids.eq("").any():
        raise ValueError("Missing patient IDs.")

    patient_ids = raw_ids.to_numpy(dtype=str)

    # ------------------------------------------
    # 2. AVERAGE SPECTRA FOR EACH PATIENT
    # ------------------------------------------

    patients, inverse = np.unique(
        patient_ids, return_inverse=True
    )

    averaged_spectra = []
    patient_labels = []
    spectra_counts = []

    for i, patient in enumerate(patients):

        mask = inverse == i

        patient_spectra = spectra[mask]
        patient_classes = np.unique(labels[mask])

        # Require one consistent class per patient
        if len(patient_classes) != 1:
            raise ValueError(
                f"Patient {patient} has both RP classes. "
                "Check labels before averaging."
            )

        # Average across spectra, separately at each
        # of the 882 Raman points
        mean_spectrum = patient_spectra.mean(
            axis=0, dtype=np.float64
        )

        averaged_spectra.append(mean_spectrum)
        patient_labels.append(patient_classes[0])
        spectra_counts.append(len(patient_spectra))

    spectra = np.array(averaged_spectra, dtype=np.float32)
    labels = np.array(patient_labels, dtype=np.int64)
    patient_ids = patients
    spectra_counts = np.array(spectra_counts)

    print("\nPATIENT AVERAGING")
    print("-------------------------------")
    print(f"Original spectra: {len(data)}")
    print(f"Unique patients: {len(patients)}")
    print(f"Averaged spectra: {len(spectra)}")
    print(f"Raman points: {spectra.shape[1]}")
    print(f"Min spectra/patient: {spectra_counts.min()}")
    print(f"Max spectra/patient: {spectra_counts.max()}")
    print(f"Mean spectra/patient: {spectra_counts.mean():.1f}")

    # ------------------------------------------
    # 3. STRATIFIED PATIENT-LEVEL SPLITTING
    # ------------------------------------------

    rng = np.random.default_rng(seed)

    patient_class = dict(zip(patient_ids, labels))

    def split_by_patient_class(candidates, train_fraction):

        left, right = [], []

        for cls in (0, 1):

            cls_ids = np.array([
                p for p in candidates
                if patient_class[p] == cls
            ])

            if len(cls_ids) < 2:
                raise ValueError(
                    f"Class {cls} has too few patients "
                    "for stratified splitting."
                )

            cls_ids = rng.permutation(cls_ids)

            n_left = int(
                np.floor(train_fraction * len(cls_ids) + 0.5)
            )

            if not 1 <= n_left < len(cls_ids):
                raise ValueError(
                    f"Cannot split class {cls} into "
                    "nonempty groups."
                )

            left.extend(cls_ids[:n_left])
            right.extend(cls_ids[n_left:])

        return np.array(left), np.array(right)

    # 80% train+validation, 20% test
    trainval_ids, test_ids = split_by_patient_class(
        patient_ids, 0.80
    )

    # 87.5% of trainval = 70% of all patients
    train_ids, val_ids = split_by_patient_class(
        trainval_ids, 0.875
    )

    train_mask = np.isin(patient_ids, train_ids)
    val_mask = np.isin(patient_ids, val_ids)
    test_mask = np.isin(patient_ids, test_ids)

    assert np.all(
        train_mask.astype(int)
        + val_mask.astype(int)
        + test_mask.astype(int) == 1
    )

    # ------------------------------------------
    # 4. STANDARDIZATION USING TRAINING ONLY
    # ------------------------------------------

    mu = spectra[train_mask].mean(
        axis=0, dtype=np.float64
    )

    sigma = spectra[train_mask].astype(
        np.float64
    ).std(axis=0, ddof=1)

    sigma[(sigma == 0) | ~np.isfinite(sigma)] = 1.0

    def normalized(mask):
        return (
            (spectra[mask] - mu) / sigma
        ).astype(np.float32)

    x_train = normalized(train_mask)
    x_val = normalized(val_mask)
    x_test = normalized(test_mask)

    y_train = labels[train_mask]
    y_val = labels[val_mask]
    y_test = labels[test_mask]

    # ------------------------------------------
    # 5. SAVE OUTPUT FILES
    # ------------------------------------------

    out_dir.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        out_dir / "patient_split.npz",
        X_train=x_train,
        y_train=y_train,
        X_val=x_val,
        y_val=y_val
    )

    np.savez_compressed(
        out_dir / "heldout_test.npz",
        X_test=x_test,
        y_test=y_test,
        patient_ids=patient_ids[test_mask]
    )

    np.savez_compressed(
        out_dir / "standardization.npz",
        mu=mu,
        sigma=sigma
    )

    # Save unstandardized patient mean spectra,
    # useful for plotting and checking the data.
    averaged_df = pd.DataFrame(
        spectra,
        columns=data.columns[6:]
    )

    averaged_df.insert(0, "Patient_ID", patient_ids)
    averaged_df.insert(1, "RP_Label", np.where(
        labels == 1, "RP2+", "Not RP2+"
    ))
    averaged_df.insert(
        2, "Number_of_Spectra", spectra_counts
    )

    averaged_df.to_csv(
        out_dir / "patient_averaged_spectra.csv",
        index=False
    )

    # ------------------------------------------
    # 6. PRINT SPLIT INFORMATION
    # ------------------------------------------

    print("\nDATASET SPLIT")
    print("-------------------------------")

    for name, mask in [
        ("Train", train_mask),
        ("Validation", val_mask),
        ("Test", test_mask)
    ]:

        counts = np.bincount(
            labels[mask], minlength=2
        )

        print(
            f"{name:>10}: {mask.sum():>4} patients, "
            f"Not RP2+={counts[0]}, RP2+={counts[1]}"
        )

    print(f"\nSaved in: {out_dir}")
    print("Each CNN sample now represents ONE patient.")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--csv",
        type=Path,
        default=Path(
            r"C:\Users\ehendr02\Desktop\CMPE 401\Spectra_With_Metadata_Clean_Including_Location_975Corrected.csv"
        )
    )

    parser.add_argument(
        "--out",
        type=Path,
        default=None
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=1
    )

    args = parser.parse_args()

    prepare(
        args.csv,
        args.out or Path(__file__).resolve().parent,
        args.seed
    )


if __name__ == "__main__":
    main()
