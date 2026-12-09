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

import csv
import sys
from pathlib import Path
from platform import node
import matplotlib.pyplot as plt 
import numpy as np

COMMON_DIR = Path('/home/j/Documents/box/codes/common')
sys.path.insert(0, str(COMMON_DIR))
import common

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

def plot_truth_and_predicted_map(truth_data, predicted_data, file_names_test, parameters, testing_data_flag, arrhythmia_flag):
    if testing_data_flag == 1:
        segment_counts = []
        electrode_counts = []
        for file_name in file_names_test:
            name_prefix = file_name.removesuffix('_clinical_data.npz')
            catheter_path = parameters['data_folder_patient'] / f'{name_prefix}_carto_catheter_processed.npz'
            with np.load(catheter_path, allow_pickle=False) as catheter_data:
                n_segments, n_electrodes_per_segment, _ = catheter_data['electrode_positions'].shape
            n_electrodes = n_segments * n_electrodes_per_segment
            segment_counts.append(n_segments)
            electrode_counts.append(n_electrodes)
            print(f'{file_name}: {n_segments} catheter recording segments, {n_electrodes} total electrodes')

        for label, counts in (('Catheter recording segments', segment_counts),
                              ('Total electrodes', electrode_counts)):
            if counts:
                print(f'{label}: {np.mean(counts):.1f} +/- {np.std(counts):.1f} (n={len(counts)})')
            else:
                print(f'{label}: unavailable (n=0)')

    n_samples = len(predicted_data)
    focal_errors = []
    phase_errors = []

    for sample_id in np.arange(n_samples):
        print(f'plotting sample {sample_id+1}/{n_samples}')

        # load geometry data
        if testing_data_flag == 0: # simulation
            name_prefix = file_names_test[sample_id].split('_simulation_results_')[0]
        elif testing_data_flag == 1: # clinical
            name_prefix = file_names_test[sample_id].split('_clinical_data')[0]

        mesh_data = np.load(parameters['data_folder_mesh'] / f'{name_prefix}_mesh.npz', allow_pickle=True)
        node = mesh_data['voxel2mm_1mm_spacing']
        node = node - np.round(node.mean(axis=0)).astype(int) # shape (n_nodes, 3)

        if arrhythmia_flag == 0: # focal
            data_truth = truth_data[sample_id].flatten()
            data_predicted = predicted_data[sample_id].flatten()
            color_tpye = 'red-blue'
        if arrhythmia_flag == 1: # flutter
            truth_channels = truth_data[sample_id]
            predicted_channels = predicted_data[sample_id]
            if hasattr(truth_channels, 'detach'):
                truth_channels = truth_channels.detach().cpu().numpy()
            if hasattr(predicted_channels, 'detach'):
                predicted_channels = predicted_channels.detach().cpu().numpy()

            truth_sin = truth_channels[0]
            truth_cos = truth_channels[1]
            truth_no_value = truth_channels[2] > 0.5
            data_truth = np.mod(np.arctan2(truth_sin, truth_cos), 2 * np.pi) / (2 * np.pi)
            data_truth[truth_no_value] = np.nan

            predicted_sin = predicted_channels[0]
            predicted_cos = predicted_channels[1]
            predicted_no_value = predicted_channels[2] > 0.5
            data_predicted = np.mod(np.arctan2(predicted_sin, predicted_cos), 2 * np.pi) / (2 * np.pi)
            data_predicted[predicted_no_value] = np.nan
            
            color_tpye = 'red-magenta'

        # plot truth map
        fig_name = parameters['result_folder'] / f'{file_names_test[sample_id][:-4]}_map_truth.png'
        common.electroanatomical_map_on_voxel_cube(node, data_truth, color_tpye, fig_name)

        # plot predicted map
        error_mae = np.nanmean(np.abs(data_predicted - data_truth)) # mean absolute error on normalized activation time
        fig_name = parameters['result_folder'] / f'{file_names_test[sample_id][:-4]}_map_predict_MAE_{error_mae:.4f}.png'
        common.electroanatomical_map_on_voxel_cube(node, data_predicted, color_tpye, fig_name)

        # errors
        if arrhythmia_flag == 0: # focal
            early_cutoff_ms = 10 # relative to the earliest activation in this sample
            if testing_data_flag == 0: # simulation
                # Recover the time span used to normalize this sample's activation map.
                with np.load(parameters['data_folder_simulation'] / file_names_test[sample_id]) as simulation_data:
                    activation_times = simulation_data['lat_voxel'][mesh_data['voxel_id_of_voxel2mm']]
                activation_range_ms = np.nanmax(activation_times) - np.nanmin(activation_times)
                truth_early = np.isfinite(data_truth) & (data_truth * activation_range_ms < early_cutoff_ms)
                predicted_early = np.zeros(node.shape[0], dtype=bool)
                finite_predicted = np.isfinite(data_predicted)
                if finite_predicted.any():
                    predicted_relative_times = (data_predicted[finite_predicted] - data_predicted[finite_predicted].min()) * activation_range_ms
                    predicted_early[finite_predicted] = predicted_relative_times < early_cutoff_ms
            elif testing_data_flag == 1: # clinical
                with np.load(parameters['data_folder_processed_clinical'] / file_names_test[sample_id], allow_pickle=True) as clinical_data:
                    electrode_times = clinical_data['activation_times']
                    voxel_ids = clinical_data['voxel2mm_id_of_electrode']
                # This is the range used to normalize the clinical target.
                activation_range_ms = np.nanmax(electrode_times) - np.nanmin(electrode_times)
                mapped = np.isfinite(electrode_times) & np.isfinite(voxel_ids)
                truth_early = np.zeros(node.shape[0], dtype=bool)
                predicted_early = np.zeros(node.shape[0], dtype=bool)
                if mapped.any():
                    mapped_times = electrode_times[mapped]
                    mapped_voxel_ids = voxel_ids[mapped].astype(int)
                    mapped_relative_times = mapped_times - mapped_times.min()
                    truth_early[mapped_voxel_ids[mapped_relative_times < early_cutoff_ms]] = True
                    predicted_values = data_predicted[mapped_voxel_ids]
                    finite_predicted = np.isfinite(predicted_values)
                    if finite_predicted.any():
                        predicted_relative_times = (predicted_values[finite_predicted] - predicted_values[finite_predicted].min()) * activation_range_ms
                        predicted_early[mapped_voxel_ids[finite_predicted]] = predicted_relative_times < early_cutoff_ms

            activation_time_error = error_mae * activation_range_ms
            print(f'  MAE on activation time: {activation_time_error:.4f} ms')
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
            focal_errors.append((file_names_test[sample_id], activation_time_error, focal_source_error))

        elif arrhythmia_flag == 1: # flutter
            phase_error = error_mae * 360
            print(f'  MAE on phase: {phase_error:.4f} degrees')
            phase_errors.append((file_names_test[sample_id], phase_error))

    if arrhythmia_flag == 0: # focal
        error_path = parameters['result_folder'] / 'focal_prediction_errors.csv'
        with open(error_path, 'w', newline='') as error_file:
            writer = csv.writer(error_file)
            writer.writerow(('file_name', 'activation_time_error_ms', 'focal_source_error_mm'))
            for file_name, activation_time_error, focal_source_error in focal_errors:
                writer.writerow((file_name, f'{activation_time_error:.6f}', f'{focal_source_error:.6f}'))
        print(f'Saved focal prediction errors to {error_path}')

        for label, values, unit in (
            ('Activation time error', [row[1] for row in focal_errors], 'ms'),
            ('Focal source location error', [row[2] for row in focal_errors], 'mm'),
        ):
            finite_values = np.asarray(values)[np.isfinite(values)]
            if finite_values.size:
                print(f'{label}: {finite_values.mean():.1f} +/- {finite_values.std():.1f} {unit} (n={finite_values.size})')
            else:
                print(f'{label}: unavailable (n=0)')
    elif arrhythmia_flag == 1: # flutter
        error_path = parameters['result_folder'] / 'flutter_prediction_errors.csv'
        with open(error_path, 'w', newline='') as error_file:
            writer = csv.writer(error_file)
            writer.writerow(('file_name', 'phase_error_degrees'))
            for file_name, phase_error in phase_errors:
                writer.writerow((file_name, f'{phase_error:.6f}'))
        print(f'Saved flutter prediction errors to {error_path}')

        finite_errors = np.asarray([error for _, error in phase_errors])
        finite_errors = finite_errors[np.isfinite(finite_errors)]
        if finite_errors.size:
            print(f'Phase error: {finite_errors.mean():.1f} +/- {finite_errors.std():.1f} degrees (n={finite_errors.size})')
        else:
            print('Phase error: unavailable (n=0)')
