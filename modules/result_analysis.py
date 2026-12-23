# Copyright 2026 Jiyue He
# Contact: jiyuehe@alumni.upenn.edu
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from .clinical_data_plots import save_map_comparison
from .interpolation import interpolate_voxel_field


def plot_loss_history(result_folder):
    loss_history_path = result_folder / 'loss_history.txt'
    train_loss_history = []
    val_loss_history = []
    with open(loss_history_path, 'r') as f:
        for line in f:
            if line != 'train_loss\tval_loss\n':
                parts = line.strip().split('\t')
                if len(parts) == 2:
                    train_loss_history.append(float(parts[0]))
                    val_loss_history.append(float(parts[1]))

    plt.figure()
    plt.plot(train_loss_history, 'r-', label='Training Loss')
    plt.plot(val_loss_history, 'b-', label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title(f'r: train loss ({min(train_loss_history)*10**3:.2f}e-3), b: valid loss ({min(val_loss_history)*10**3:.2f}e-3)')
    plt.legend()
    plt.grid(True)
    plt.savefig(result_folder / 'loss_history.png', dpi=100, bbox_inches="tight", pad_inches=0)
    plt.close()


def _decode_flutter_phase(channels):
    """Decode the sine and cosine channels at valid voxels, in cycles."""
    if hasattr(channels, 'detach'):
        channels = channels.detach().cpu().numpy()
    sine, cosine, missing = channels
    valid = (missing <= 0.5) & np.isfinite(sine) & np.isfinite(cosine)
    phase = np.full(sine.shape, np.nan)
    angles = np.arctan2(sine[valid], cosine[valid])
    phase[valid] = np.mod(angles, 2 * np.pi) / (2 * np.pi)
    return phase


def _align_flutter_phase(truth, predicted):
    """Return the aligned prediction, original MAE, aligned MAE and signed rotation in cycles."""
    valid = np.isfinite(truth) & np.isfinite(predicted)
    if not valid.any():
        return predicted, np.nan, np.nan, np.nan

    offsets = truth[valid].astype(np.float64) - predicted[valid]
    offsets = np.sort((offsets + 0.5) % 1.0 - 0.5)
    original_mae = np.mean(np.abs(offsets))

    # Try every way to cut the circle into one cycle. At the optimal cut,
    # the ordinary median of the unwrapped offsets is a circular median.
    n = offsets.size
    unwrapped = np.concatenate((offsets, offsets + 1.0))
    prefix = np.concatenate(([0.0], np.cumsum(unwrapped)))
    start = np.arange(n)
    end = start + n
    half = n // 2
    # Total absolute deviation from the median equals the sum of the upper
    # half minus the sum of the lower half, excluding any middle element.
    upper = prefix[end] - prefix[end - half]
    lower = prefix[start + half] - prefix[start]
    best = np.argmin(upper - lower)
    rotation = (np.median(unwrapped[best:best + n]) + 0.5) % 1.0 - 0.5
    aligned_mae = np.mean(np.abs((offsets - rotation + 0.5) % 1.0 - 0.5))

    # Keep the original reference when zero rotation is also optimal.
    if original_mae <= aligned_mae + 1e-12:
        return predicted, original_mae, original_mae, 0.0
    aligned = predicted.astype(np.float64)
    finite = np.isfinite(aligned)
    aligned[finite] = (aligned[finite] + rotation) % 1.0
    return aligned, original_mae, aligned_mae, rotation


def plot_truth_and_predicted_map(truth_data, predicted_data, file_names_test, parameters, testing_data_flag, arrhythmia_flag, electrode_masks):
    n_samples = len(predicted_data)
    focal_errors = []
    phase_errors = []

    for sample_id in np.arange(n_samples):
        print(f'plotting sample {sample_id+1}/{n_samples}')

        file_name = file_names_test[sample_id]
        if testing_data_flag == 0: # simulation
            name_prefix = file_name.split('_simulation_results_')[0]
        elif testing_data_flag == 1: # clinical
            name_prefix = file_name.split('_clinical_data')[0]

        with np.load(parameters['data_folder_mesh'] / f'{name_prefix}_mesh.npz') as mesh_data:
            node = mesh_data['voxel2mm_1mm_spacing']
            if testing_data_flag == 0:
                voxel_ids = mesh_data['voxel_id_of_voxel2mm']
                # The interpolation distance limit uses physical mm, not network grid steps.
                voxel_mm = mesh_data['voxel'][voxel_ids]
        node = node - np.round(node.mean(axis=0)).astype(int) # shape (n_nodes, 3)

        # Show only electrode locations in the first panel, before interpolation.
        if testing_data_flag == 0:
            folder = parameters['data_folder_simulation']
            with np.load(folder / file_name) as simulation:
                activation_times = simulation['lat_voxel'][voxel_ids]
            electrode_map = np.where(electrode_masks[sample_id], activation_times, np.nan)
        else:
            with np.load(parameters['data_folder_processed_clinical'] / file_name) as clinical:
                activation_times = clinical['activation_times']
                voxel_ids = clinical['voxel2mm_id_of_electrode']
            mapped = np.isfinite(activation_times) & np.isfinite(voxel_ids)
            mapped_voxel_ids = voxel_ids[mapped].astype(int)
            mapped_times = activation_times[mapped]
            electrode_map = np.full(len(node), np.nan)
            electrode_map[mapped_voxel_ids] = mapped_times

        if arrhythmia_flag == 0: # focal
            data_truth = truth_data[sample_id].flatten()
            data_predicted = predicted_data[sample_id].flatten()
            map_type = 'focal'
        elif arrhythmia_flag == 1: # flutter
            map_type = 'flutter'
            data_truth = _decode_flutter_phase(truth_data[sample_id])
            data_predicted = _decode_flutter_phase(predicted_data[sample_id])

        # Score simulations only at the retained electrodes in the left panel.
        # Keep the full truth for focal localization and the full prediction for plotting.
        mae_truth = data_truth
        if testing_data_flag == 0:
            measured = np.isfinite(electrode_map)
            mae_truth = np.where(measured, data_truth, np.nan)

        if arrhythmia_flag == 0:
            valid = np.isfinite(mae_truth) & np.isfinite(data_predicted)
            if valid.any():
                error_mae = np.mean(np.abs(data_predicted[valid] - mae_truth[valid]))
                prediction_suffix = f'MAE_{error_mae:.4f}'
            else:
                error_mae = np.nan
                prediction_suffix = 'MAE_unavailable'
        elif arrhythmia_flag == 1:
            data_predicted, original_mae, aligned_mae, rotation = _align_flutter_phase(
                mae_truth, data_predicted
            )
            if np.isfinite(rotation):
                original_deg = original_mae * 360
                aligned_deg = aligned_mae * 360
                prediction_suffix = f'aligned_MAE_{aligned_deg:.4f}deg'
                print(f'  Original phase MAE: {original_deg:.4f} degrees')
                print(f'  Aligned phase MAE: {aligned_deg:.4f} degrees')
                print(f'  Rotation applied to prediction: {rotation * 360:+.4f} degrees')
                phase_errors.append((original_deg, aligned_deg))
            else:
                prediction_suffix = 'unaligned_MAE_unavailable'
                print('  Phase MAE and rotation unavailable (no shared valid voxels)')

        stem = Path(file_name).stem
        fig_name = parameters['result_folder'] / f'{stem}_map_comparison_{prediction_suffix}.png'
        if testing_data_flag == 0:
            measured_ids = np.flatnonzero(measured)
            interpolated = interpolate_voxel_field(
                electrode_map[measured_ids], voxel_mm, measured_ids, map_type
            )
        else:
            interpolated = data_truth  # Clinical targets are already interpolated.
        save_map_comparison(node, electrode_map, interpolated, data_predicted, map_type, fig_name)

        # errors
        if arrhythmia_flag == 0: # focal
            early_cutoff_ms = 10 # relative to the earliest activation in this sample
            activation_range_ms = np.nanmax(activation_times) - np.nanmin(activation_times)
            if testing_data_flag == 0: # simulation
                truth_early = np.isfinite(data_truth) & (data_truth * activation_range_ms < early_cutoff_ms)
                predicted_early = np.zeros(node.shape[0], dtype=bool)
                finite_predicted = np.isfinite(data_predicted)
                if finite_predicted.any():
                    predicted_relative_times = (data_predicted[finite_predicted] - data_predicted[finite_predicted].min()) * activation_range_ms
                    predicted_early[finite_predicted] = predicted_relative_times < early_cutoff_ms
            elif testing_data_flag == 1: # clinical
                truth_early = np.zeros(node.shape[0], dtype=bool)
                predicted_early = np.zeros(node.shape[0], dtype=bool)
                if mapped_voxel_ids.size:
                    mapped_relative_times = mapped_times - mapped_times.min()
                    truth_early[mapped_voxel_ids[mapped_relative_times < early_cutoff_ms]] = True
                    predicted_values = data_predicted[mapped_voxel_ids]
                    finite_predicted = np.isfinite(predicted_values)
                    if finite_predicted.any():
                        predicted_relative_times = (predicted_values[finite_predicted] - predicted_values[finite_predicted].min()) * activation_range_ms
                        predicted_early[mapped_voxel_ids[finite_predicted]] = predicted_relative_times < early_cutoff_ms

            activation_time_error = error_mae * activation_range_ms
            if np.isfinite(activation_time_error):
                print(f'  MAE on activation time: {activation_time_error:.4f} ms')
            else:
                print('  MAE on activation time unavailable (no shared valid voxels)')
            if testing_data_flag == 1: # clinical
                print(f'  mapped electrodes within {early_cutoff_ms} ms: '
                      f'truth {np.count_nonzero(truth_early)}, predicted {np.count_nonzero(predicted_early)}')

            focal_source_error = np.nan
            if truth_early.any() and predicted_early.any():
                truth_location = node[truth_early].mean(axis=0)
                predicted_location = node[predicted_early].mean(axis=0)
                focal_source_error = np.linalg.norm(predicted_location - truth_location)
                print(f'  focal source location error: {focal_source_error:.4f} mm')
            else:
                voxel_type = 'mapped electrode voxels' if testing_data_flag == 1 else 'voxels'
                if not truth_early.any():
                    print(f'  no truth {voxel_type} activated before {early_cutoff_ms} ms')
                if not predicted_early.any():
                    print(f'  no predicted {voxel_type} activated before {early_cutoff_ms} ms')
                print('  focal source location error: unavailable')
            focal_errors.append((activation_time_error, focal_source_error))

    if arrhythmia_flag == 0: # focal
        for label, values, unit in (
            ('Activation time error', [row[0] for row in focal_errors], 'ms'),
            ('Focal center localization error', [row[1] for row in focal_errors], 'mm'),
        ):
            finite_values = np.asarray(values)[np.isfinite(values)]
            if finite_values.size:
                print(f'{label}: {finite_values.mean():.1f} +/- {finite_values.std():.1f}, '
                      f'({finite_values.min():.1f}-{finite_values.max():.1f}) {unit}')
            else:
                print(f'{label}: unavailable (n=0)')
    elif arrhythmia_flag == 1: # flutter
        for index, label in enumerate(('Original phase MAE', 'Aligned phase MAE')):
            errors = np.asarray([row[index] for row in phase_errors])
            if errors.size:
                print(f'{label}: {errors.mean():.1f} +/- {errors.std():.1f}, '
                      f'({errors.min():.1f}-{errors.max():.1f}) degrees')
            else:
                print(f'{label}: unavailable (n=0)')
