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

import numpy as np
import torch
import sys
import matplotlib.pyplot as plt

from pathlib import Path
COMMON_DIR = Path('/home/j/Documents/box/codes/common')
sys.path.insert(0, str(COMMON_DIR))
import common

try:
    import MinkowskiEngine as ME
except ImportError:
    ME = None

def load_npz_with_numpy2_pickle_compatibility(file_path, allow_pickle=True):
    # load npz and materialize arrays with NumPy 2.x -> 1.x pickle compatibility
    try:
        data = np.load(file_path, allow_pickle=allow_pickle)
        return {k: data[k] for k in data.files}
    except ModuleNotFoundError as e:
        if "numpy._core" not in str(e):
            raise

        # NumPy 2.x pickles may reference numpy._core.*; old NumPy exposes numpy.core.*
        sys.modules.setdefault('numpy._core', np.core)
        sys.modules.setdefault('numpy._core.multiarray', np.core.multiarray)
        sys.modules.setdefault('numpy._core._multiarray_umath', np.core._multiarray_umath)

        data = np.load(file_path, allow_pickle=allow_pickle)
        return {k: data[k] for k in data.files}

def categorize_files_into_train_validation_test(data_folder_simulation):
    train_validation_test_file_names = 'train_validation_test_file_names.txt'
    split_file_path = data_folder_simulation / train_validation_test_file_names

    if not split_file_path.exists():
        # grab file names of the simulation results
        simulation_files = list(data_folder_simulation.glob('*_simulation_results_*.npz'))

        patient_files = {}
        for simulation_file in simulation_files:
            patient_id = simulation_file.name.split('_', 1)[0]
            patient_files.setdefault(patient_id, []).append(simulation_file.name)

        patient_ids = list(patient_files)
        n_patients = len(patient_ids)

        # randomly split patients so every simulation for a patient stays together
        perm = np.random.permutation(n_patients)

        n_train = int(0.8 * n_patients)
        n_val = int(0.15 * n_patients)

        patient_indices_train = perm[:n_train]
        patient_indices_validation = perm[n_train:n_train + n_val]
        patient_indices_test = perm[n_train + n_val:]

        # write a text file to save the file names of the training, validation and test data 
        with open(split_file_path, 'w') as f:
            f.write('[train]\n')
            for idx in patient_indices_train:
                for file_name in patient_files[patient_ids[idx]]:
                    f.write(f'{file_name}\n')
            f.write('[validation]\n')
            for idx in patient_indices_validation:
                for file_name in patient_files[patient_ids[idx]]:
                    f.write(f'{file_name}\n')
            f.write('[test]\n')
            for idx in patient_indices_test:
                for file_name in patient_files[patient_ids[idx]]:
                    f.write(f'{file_name}\n')

    # load the file names of the training, validation and test data from the text file
    with open(data_folder_simulation / train_validation_test_file_names, 'r') as f:
        lines = f.readlines()
        file_names_train = []
        file_names_validation = []
        file_names_test = []
        current_section = None
        for line in lines:
            line = line.strip()
            if line == '[train]':
                current_section = 'train'
            elif line == '[validation]':
                current_section = 'validation'
            elif line == '[test]':
                current_section = 'test'
            elif line and current_section is not None:
                if current_section == 'train':
                    file_names_train.append(line)
                elif current_section == 'validation':
                    file_names_validation.append(line)
                elif current_section == 'test':
                    file_names_test.append(line)

    return file_names_train, file_names_validation, file_names_test

def normalize_to_unit_interval(values):
    values = np.asarray(values)

    if values.ndim == 1:
        min_value = np.nanmin(values)
        max_value = np.nanmax(values)
        range_value = max_value - min_value

        if range_value == 0:
            return np.where(np.isfinite(values), 0, np.nan).astype(np.float32)

        return ((values - min_value) / range_value).astype(np.float32)

    if values.ndim == 2:
        min_value = np.nanmin(values, axis=0, keepdims=True)
        max_value = np.nanmax(values, axis=0, keepdims=True)
        range_value = max_value - min_value

        zero_range_mask = (range_value == 0)
        safe_range = np.where(zero_range_mask, 1, range_value)
        normalized = (values - min_value) / safe_range
        normalized[:, zero_range_mask.squeeze(0)] = 0

        return normalized.astype(np.float32)

def load_input_and_target(start_idx, end_idx, file_names, name_prefixes, parameters, data_type, arrhythmia_flag, train_predict_flag):
    data_folder_simulation = parameters['data_folder_simulation'] 
    data_folder_processed_clinical = parameters['data_folder_processed_clinical']
    data_folder_mesh = parameters['data_folder_mesh']

    N_different_electrode_distributions = 3 # number of different electrode distributions to generate for each simulation during training

    x_temp = [] # input. electrograms of all voxels
    nodes_temp = [] # input. xyz coordinates of the x_temp
    y_temp = [] # target
    for i in range(start_idx, end_idx):
        # load electrode coordinates
        # ------------------------------
        mesh_file_name = name_prefixes[i] + '_mesh.npz'
        with np.load(data_folder_mesh / mesh_file_name, allow_pickle=False) as mesh_data:
            voxel2mm = mesh_data['voxel2mm_1mm_spacing']
            voxel_id_of_voxel2mm = mesh_data['voxel_id_of_voxel2mm']

        node = voxel2mm - np.round(voxel2mm.mean(axis=0)).astype(int) # center the coordinates at the origin and convert to integers. shape (n_nodes, 3)
        n_nodes = node.shape[0]

        # load target data
        # ------------------------------
        if data_type == 0: # simulation
            with np.load(data_folder_simulation / file_names[i], allow_pickle=False) as simulation_results:
                lat_voxel = simulation_results['lat_voxel'].astype(np.float32) # shape (n_nodes,). nan values indicate missing activation times
            activation_times = lat_voxel[voxel_id_of_voxel2mm]
        elif data_type == 1: # clinical
            clinical_data_file_name = name_prefixes[i] + '_clinical_data.npz'
            clinical_data = load_npz_with_numpy2_pickle_compatibility(data_folder_processed_clinical / clinical_data_file_name, allow_pickle=True)
            activation_times = clinical_data['activation_time_interpolated'] # shape (n_nodes,). nan values indicate missing activation times
        
        activation_times_normalized = normalize_to_unit_interval(activation_times)

        if arrhythmia_flag == 0: # focal
            y = activation_times_normalized
        elif arrhythmia_flag == 1: # flutter
            phase = 2 * np.pi * activation_times_normalized
            y1 = np.sin(phase)
            y2 = np.cos(phase)

            no_value_mask = ~np.isfinite(activation_times)
            y1 = np.where(no_value_mask, np.nan, y1)
            y2 = np.where(no_value_mask, np.nan, y2)

            y3 = no_value_mask.astype(np.float32)

            y = np.stack((y1, y2, y3), axis=1)

        # load electrograms
        # ------------------------------
        if data_type == 0: # simulation
            file_names_electrogram_results = data_folder_simulation / file_names[i].replace('_simulation_results_', '_electrogram_results_')
            with np.load(file_names_electrogram_results, allow_pickle=False) as electrogram_results:
                # load electrogram
                x_electrode = electrogram_results['electrogram_unipolar'][parameters['t_start']:parameters['t_end']:parameters['time_step'], :] # shape (t, n_electrode)

            x_variants = []
            if train_predict_flag == 1: # 1: train
                for _ in range(N_different_electrode_distributions):
                    x = x_electrode.copy()

                    # make some of the electrodes have no electrogram data by setting them to zero
                    all_electrode_id = np.arange(x_electrode.shape[1])
                    electrode_id_remaining = all_electrode_id.copy()

                    # randomly remove 70% fo the electrodes
                    electrode_id_to_remove = np.random.choice(x_electrode.shape[1], size=int(0.7 * x_electrode.shape[1]), replace=False)
                    electrode_id_remaining = np.setdiff1d(electrode_id_remaining, electrode_id_to_remove)

                    # number of clusters to remove
                    n_clusters = np.random.randint(5, 15)

                    # select some elements in electrode_id_remaining as the cluster centers to remove
                    cluster_centers = np.random.choice(electrode_id_remaining, size=n_clusters, replace=False)

                    # remove the clusters
                    electrode_id_to_remove = []
                    for n in range(n_clusters):
                        # size of the cluster
                        cluster_size = np.random.randint(4, 8) # since we are using voxel2mm_1mm_spacing, a cluster_size of 5 would correspond to a 5x2=10 mm size in the atrium

                        # find all the electrodes that are within the cluster_size of the cluster center
                        cluster_center = cluster_centers[n]
                        cluster_electrodes = np.where(
                            np.linalg.norm(node[electrode_id_remaining] - node[cluster_center], axis=1) <= cluster_size
                        )[0]
                        electrode_id_to_remove.extend(electrode_id_remaining[cluster_electrodes].tolist())

                    electrode_id_remaining = np.setdiff1d(electrode_id_remaining, electrode_id_to_remove)

                    # number of clusters to add
                    n_clusters_to_add = np.random.randint(3, 10)

                    # select some elements in all_electrode_id as the cluster centers to add
                    cluster_centers_to_add = np.random.choice(all_electrode_id, size=n_clusters_to_add, replace=False)

                    # add the clusters
                    for n in range(n_clusters_to_add):
                        # size of the cluster
                        cluster_size = np.random.randint(2, 4) # since we are using voxel2mm_1mm_spacing, a cluster_size of 5 would correspond to a 5x2=10 mm size in the atrium

                        # find all the electrodes that are within the cluster_size of the cluster center
                        cluster_center = cluster_centers_to_add[n]
                        cluster_electrodes = np.where(
                            np.linalg.norm(node[all_electrode_id] - node[cluster_center], axis=1) <= cluster_size
                        )[0]
                        electrode_id_remaining = np.union1d(electrode_id_remaining, all_electrode_id[cluster_electrodes])

                    # remove electrodes
                    electrode_id_to_remove = np.setdiff1d(all_electrode_id, electrode_id_remaining)
                    x[:, electrode_id_to_remove] = 0

                    x_variants.append(x)

                    debug_plot = 0
                    if debug_plot == 1:
                        electrodes = node[electrode_id_remaining,:]
                        import plotly.graph_objects as go

                        elev, azim = 70, -70
                        elev_rad, azim_rad = np.deg2rad([elev, azim])
                        camera_eye = dict(
                            x=2 * np.cos(elev_rad) * np.cos(azim_rad),
                            y=2 * np.cos(elev_rad) * np.sin(azim_rad),
                            z=2 * np.sin(elev_rad),
                        )
                        fig = go.Figure(data=[
                            go.Scatter3d(
                                x=node[:, 0],
                                y=node[:, 1],
                                z=node[:, 2],
                                mode='markers',
                                marker=dict(size=1, color='gray'),
                            ),
                            go.Scatter3d(
                                x=electrodes[:, 0],
                                y=electrodes[:, 1],
                                z=electrodes[:, 2],
                                mode='markers',
                                marker=dict(size=3, color='blue'),
                            ),
                        ])
                        fig.update_layout(
                            scene=dict(
                                xaxis=dict(visible=False),
                                yaxis=dict(visible=False),
                                zaxis=dict(visible=False),
                                aspectmode='data',
                                dragmode='orbit',
                                camera=dict(eye=camera_eye),
                            ),
                            showlegend=False,
                        )

                        figure_name = file_names[i].replace('_simulation_results_', '_electrodes_')
                        figure_path = parameters['result_folder'] / f'{figure_name}'
                        fig.write_html(str(figure_path.with_suffix('.html')))
                        fig.write_image(str(figure_path.with_suffix('.png')), scale=2)
                        common.crop_image(str(figure_path.with_suffix('.png')))
            elif train_predict_flag == 0: # 0: predict
                x_variants.append(x_electrode)
        elif data_type == 1: # clinical
            # load electrogram
            egm = clinical_data['electrogram_qrs_subtracted'] # shape (n_electrode, t)
            x_electrode = egm.T # shape (t, n_electrode)

            voxel2mm_id_of_electrode = np.asarray(clinical_data['voxel2mm_id_of_electrode'])

            # electrograms on all nodes
            x = np.zeros((x_electrode.shape[0], n_nodes))
            mapped_electrodes = np.isfinite(voxel2mm_id_of_electrode)
            mapped_voxel_ids = voxel2mm_id_of_electrode[mapped_electrodes].astype(np.int64)
            x[:, mapped_voxel_ids] = x_electrode[:, mapped_electrodes]
            x_variants = [x]

        for x in x_variants:
            # apply a window to preserve only a single activation: retain a 50 ms window centered on the activation, with a 25 ms cosine taper on each side
            n_time = x.shape[0]
            distance_from_activation = np.abs(np.arange(n_time)[:, None] - activation_times[None, :])
            taper_fraction = np.clip((distance_from_activation - 25) / 25, 0, 1)
            window = 0.5 * (1 + np.cos(np.pi * taper_fraction))
            window[:, ~np.isfinite(activation_times)] = 0
            x = x * window

            # normalize electrogram to unit interval
            x = normalize_to_unit_interval(x)
        
            # plot some of the electrograms for debugging
            debug_plot = 0
            if debug_plot == 1:
                ids = np.random.choice(x_electrode.shape[1], size=5, replace=False)
                plt.figure(figsize=(10, 6))
                for i in range(len(ids)):
                    plt.plot(x[:, ids[i]] + i*2, label=f'Node {ids[i]}')
                plt.title(f'electrograms as training inputs')
                plt.xlabel('Time (ms)')
                plt.ylabel('Normalized Amplitude')
                plt.legend()
                figure_path = parameters['result_folder'] / f'electrograms.png'
                plt.savefig(figure_path)
                plt.close()
        
            b = len(x_temp) # each electrode distribution is a separate sparse-tensor batch item
            batch_indices = torch.full((n_nodes, 1), b, dtype=torch.int32)
            nodes_temp.append(torch.cat([batch_indices, torch.from_numpy(node).int()], dim=1)) # repeatedly stack the same node coordinates for each electrode distribution, since the nodes are the same for all electrode distributions
            x_temp.append(x)
            y_temp.append(y) # repeatly stack y for each electrode distribution, since the target is the same for all electrode distributions

    nodes_batch = torch.cat(nodes_temp, dim=0).to(parameters['device'])  # (batch * n_nodes, 4) = [batch_indices | x | y | z]

    # build feats_batch: (batch * n_nodes, t)
    feats_list = [torch.from_numpy(x).float().T for x in x_temp]  # each: (n_nodes, t)
    feats_batch = torch.cat(feats_list, dim=0).to(parameters['device'])

    # build targets_batch: (batch * n_nodes, n_output_channels)
    targets_list = [
        torch.from_numpy(y).float() if y.ndim == 2 else torch.from_numpy(y).float().reshape(-1, 1)
        for y in y_temp
    ]
    targets_batch = torch.cat(targets_list, dim=0).to(parameters['device'])

    # create MinkowskiEngine sparse tensor
    neural_network_input = ME.SparseTensor(features=feats_batch, coordinates=nodes_batch, device=parameters['device'])
    neural_network_target = ME.SparseTensor(features=targets_batch, coordinates=nodes_batch, device=parameters['device'])

    return neural_network_input, neural_network_target
