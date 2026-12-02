"""Browse an HVSMR MRI volume and its matching segmentation by patient."""

from pathlib import Path
import re
import sys

import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.widgets import Slider


PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_ROOT / "dataset" / "HVSMR" / "cropped" / "cropped"
PATIENT_MIN = 0
PATIENT_MAX = 59


def find_mri(patient_number):
    patient_id = f"pat{patient_number}"
    candidates = []

    for path in DATASET_DIR.rglob("*"):
        # Ignore macOS metadata and archive folders.
        if "__MACOSX" in path.parts or path.name.startswith("._"):
            continue

        if not path.is_file():
            continue

        name = path.name.lower()

        # Match MRI files only, not segmentation files.
        if re.fullmatch(
            rf"{patient_id}(?:_cropped)?\.nii(?:\.gz)?",
            name,
            flags=re.IGNORECASE,
        ):
            candidates.append(path)

    candidates.sort(
        key=lambda p: ("cropped" not in p.name.lower(), str(p))
    )
    return candidates[0] if candidates else None


def find_segmentation(patient_number, mri_path):
    patient_id = f"pat{patient_number}"
    candidates = []

    for root in [DATASET_DIR, PROJECT_ROOT / "dataset"]:
        if not root.exists():
            continue

        for path in root.rglob("*"):
            if "__MACOSX" in path.parts or path.name.startswith("._"):
                continue

            if not path.is_file():
                continue

            if path.resolve() == mri_path.resolve():
                continue

            name = path.name.lower()

            if not (name.endswith(".nii") or name.endswith(".nii.gz")):
                continue

            if not re.search(
                rf"(?<![a-z0-9]){patient_id}(?!\d)",
                name,
                flags=re.IGNORECASE,
            ):
                continue

            if re.search(
                r"seg|label|mask|ground.?truth|gt",
                name,
                flags=re.IGNORECASE,
            ):
                candidates.append(path)

    candidates.sort(
        key=lambda p: ("cropped" not in p.name.lower(), str(p))
    )
    return candidates[0] if candidates else None


def load_volume(path):
    """Load a NIfTI file as a 3D array, accepting a singleton 4th axis."""
    image = nib.load(str(path))
    volume = np.asanyarray(image.dataobj)

    if volume.ndim == 4 and volume.shape[-1] == 1:
        volume = volume[..., 0]

    if volume.ndim != 3:
        raise ValueError(
            f"Expected a 3D volume, but {path.name} has shape {volume.shape}."
        )

    return volume, image


def make_segmentation_colormap(label_count):
    """Return transparent background plus distinct colors for label values."""
    base = plt.get_cmap("tab20")
    colors = [(0, 0, 0, 0)]
    for i in range(max(1, label_count - 1)):
        colors.append(base(i % 20))
    return ListedColormap(colors)


def main():
    if not DATASET_DIR.is_dir():
        print(f"Dataset folder not found:\n{DATASET_DIR}")
        print("Update DATASET_DIR near the top of this script if your files are elsewhere.")
        return

    print(f"Dataset folder: {DATASET_DIR}")
    print(f"Enter a patient number from {PATIENT_MIN} to {PATIENT_MAX}.")

    while True:
        patient_text = input("Patient number (0-59, or q to quit): ").strip().lower()
        if patient_text in {"q", "quit", "exit"}:
            return

        try:
            patient_number = int(patient_text)
        except ValueError:
            print("Please enter a whole number from 0 to 59, or q to quit.")
            continue

        if not PATIENT_MIN <= patient_number <= PATIENT_MAX:
            print("Please enter a patient number from 0 to 59.")
            continue
        break

    mri_path = find_mri(patient_number)
    if mri_path is None:
        print(f"\nNo MRI file was found for patient {patient_number} (pat{patient_number}).")
        print("Available MRI files found in the dataset folder:")
        shown = set()
        if DATASET_DIR.exists():
            for path in DATASET_DIR.rglob("*"):
                if "__MACOSX" in path.parts or path.name.startswith("._"):
                    continue
                if not path.is_file():
                    continue
                if re.fullmatch(r"pat\d+(?:_cropped)?\.nii(?:\.gz)?", path.name, re.I):
                    shown.add(path.name)
        if shown:
            print("\n".join(sorted(
                shown,
                key=lambda name: int(re.search(r"pat(\d+)", name, re.I).group(1)),
            )))
        else:
            print("No matching MRI files were found. Check the dataset folder and filenames.")
        return

    try:
        mri, _ = load_volume(mri_path)
    except Exception as exc:
        print(f"Could not load MRI file {mri_path}:\n{exc}")
        return

    seg_path = find_segmentation(patient_number, mri_path)
    segmentation = None
    if seg_path is not None:
        try:
            segmentation, _ = load_volume(seg_path)
        except Exception as exc:
            print(f"Found a possible segmentation file but could not load it:\n{seg_path}\n{exc}")
            seg_path = None

    if segmentation is not None and segmentation.shape != mri.shape:
        print("WARNING: MRI and segmentation dimensions do not match.")
        print(f"MRI shape: {mri.shape}")
        print(f"Segmentation shape: {segmentation.shape}")
        print("The segmentation overlay is disabled because alignment cannot be guaranteed.")
        segmentation = None

    print(f"\nMRI file: {mri_path}")
    print(f"MRI shape: {mri.shape}")
    if seg_path is not None and segmentation is not None:
        print(f"Segmentation file: {seg_path}")
        print(f"Segmentation labels: {np.unique(segmentation).tolist()}")
    else:
        print("No usable ground-truth segmentation was found for this patient.")
        print("The MRI will still be shown without a segmentation overlay.")

    number_of_slices = mri.shape[2]
    initial_slice = number_of_slices // 2

    fig, axes = plt.subplots(1, 3, figsize=(15, 7))
    fig.subplots_adjust(left=0.03, right=0.98, top=0.84, bottom=0.20, wspace=0.12)
    fig.patch.set_facecolor("#f7f8fc")
    fig.suptitle(
        f"HVSMR Dataset — pat{patient_number}",
        fontsize=17,
        fontweight="bold",
    )

    mri_slice = mri[:, :, initial_slice].T
    mri_artist = axes[0].imshow(mri_slice, cmap="gray", origin="lower")
    axes[0].set_title("Original MRI", fontsize=12, fontweight="bold")
    axes[2].imshow(mri_slice, cmap="gray", origin="lower")

    segmentation_artist = None
    overlay_artist = None
    if segmentation is not None:
        label_values = np.unique(segmentation)
        nonzero_labels = label_values[label_values != 0]
        label_count = max(2, int(np.max(nonzero_labels)) + 1) if len(nonzero_labels) else 2
        segmentation_cmap = make_segmentation_colormap(label_count)
        seg_slice = segmentation[:, :, initial_slice].T

        segmentation_artist = axes[1].imshow(
            seg_slice,
            cmap=segmentation_cmap,
            vmin=0,
            vmax=max(1, label_count - 1),
            origin="lower",
            interpolation="nearest",
        )
        axes[1].set_title("Ground-Truth Segmentation", fontsize=12, fontweight="bold")

        overlay_data = np.ma.masked_where(seg_slice == 0, seg_slice)
        overlay_artist = axes[2].imshow(
            overlay_data,
            cmap=segmentation_cmap,
            vmin=0,
            vmax=max(1, label_count - 1),
            origin="lower",
            interpolation="nearest",
            alpha=0.60,
        )
        axes[2].set_title("MRI + Segmentation", fontsize=12, fontweight="bold")
    else:
        axes[1].text(
            0.5, 0.5, "Segmentation unavailable",
            ha="center", va="center", transform=axes[1].transAxes,
        )
        axes[1].set_title("Ground-Truth Segmentation", fontsize=12, fontweight="bold")
        axes[2].text(
            0.5, 0.05, "No matching label file found",
            ha="center", va="bottom", color="yellow",
            transform=axes[2].transAxes,
            bbox={"facecolor": "black", "alpha": 0.6, "pad": 4},
        )
        axes[2].set_title("MRI (no overlay)", fontsize=12, fontweight="bold")

    for axis in axes:
        axis.axis("off")

    slider_axis = fig.add_axes([0.19, 0.095, 0.62, 0.035])
    slice_slider = Slider(
        slider_axis,
        "Slice",
        0,
        number_of_slices - 1,
        valinit=initial_slice,
        valstep=1,
    )

    def update_slice(value):
        slice_index = int(value)
        new_mri_slice = mri[:, :, slice_index].T
        mri_artist.set_data(new_mri_slice)
        axes[2].images[0].set_data(new_mri_slice)

        if segmentation is not None:
            new_seg_slice = segmentation[:, :, slice_index].T
            segmentation_artist.set_data(new_seg_slice)
            overlay_artist.set_data(np.ma.masked_where(new_seg_slice == 0, new_seg_slice))

        fig.canvas.draw_idle()

    slice_slider.on_changed(update_slice)
    plt.show()


if __name__ == "__main__":
    main()
