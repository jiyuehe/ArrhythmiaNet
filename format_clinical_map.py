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

#%%
from pathlib import Path
import numpy as np
import plotly.graph_objects as go
import modules
from scipy.interpolate import griddata
from scipy.spatial import QhullError, cKDTree

#%%
# interpolate activation times from mapped electrodes to all voxels
def interpolate_voxel_field(activation_times, voxel2mm, voxel2mm_id_of_electrode, map_type):
    extrapolation_limit_mm = 5

    valid_electrodes = np.isfinite(activation_times) & np.isfinite(voxel2mm_id_of_electrode)
    if not np.any(valid_electrodes):
        return np.full(voxel2mm.shape[0], np.nan)

    source_voxel_ids = voxel2mm_id_of_electrode[valid_electrodes].astype(np.int64)
    source_points = voxel2mm[source_voxel_ids]
    source_values = activation_times[valid_electrodes]
    if map_type == 'flutter':
        finite_activation_times = activation_times[np.isfinite(activation_times)]
        activation_min = finite_activation_times.min()
        cycle_length = np.ptp(finite_activation_times) # range of activation times: max(activation_times) - min(activation_times)
        phase = (2 * np.pi * (source_values - activation_min) / cycle_length
                 if cycle_length > 0 else np.zeros_like(source_values))
        values_to_interpolate = np.column_stack((np.sin(phase), np.cos(phase)))
    else:
        values_to_interpolate = source_values

    linear_values = None
    if source_voxel_ids.size >= 4:
        try:
            linear_values = griddata(source_points, values_to_interpolate, voxel2mm, method='linear')
        except (QhullError, ValueError):
            pass

    interpolated = (
        np.full((voxel2mm.shape[0],) + values_to_interpolate.shape[1:], np.nan)
        if linear_values is None else np.asarray(linear_values)
    )
    if map_type == 'flutter':
        # A zero-length sine/cosine vector has no defined phase.
        missing = ~np.isfinite(interpolated).all(axis=1) | (np.linalg.norm(interpolated, axis=1) < 1e-12)
    else:
        missing = ~np.isfinite(interpolated)
    if np.any(missing):
        missing_ids = np.flatnonzero(missing)
        distances, nearest_source_ids = cKDTree(source_points).query(voxel2mm[missing_ids])
        within_limit = distances <= extrapolation_limit_mm
        interpolated[missing_ids[within_limit]] = values_to_interpolate[nearest_source_ids[within_limit]]
    if map_type == 'flutter':
        interpolated[source_voxel_ids] = values_to_interpolate
        phase = np.mod(np.arctan2(interpolated[:, 0], interpolated[:, 1]), 2 * np.pi)
        phase[np.isclose(phase, 2 * np.pi, rtol=0, atol=1e-12)] = 0
        interpolated_lat = activation_min + phase * cycle_length / (2 * np.pi)
        interpolated_lat[source_voxel_ids] = source_values
        return interpolated_lat

    interpolated[source_voxel_ids] = source_values

    return interpolated

#%%
parameters = {}
parameters['data_folder_patient'] = Path('/home/j/Documents/box/carto3_files/data_npz/good')
parameters['result'] = Path(__file__).resolve().parent / 'result'
parameters['mesh_npz'] = Path('/home/j/Desktop/ssd/carto3_data/processed')
parameters['processed_clinical_data'] = parameters['result'] / 'processed_clinical_data'
parameters['processed_clinical_data'].mkdir(exist_ok=True)

clinical_file_paths = list(parameters['data_folder_patient'].glob('*_carto_catheter_processed.npz'))

# sort file names according to the patient id in front of the first '_'
clinical_file_paths.sort(key=lambda file: int(file.name.split('_', 1)[0]))

focal_patient_id = [10, 16, 37, 41, 49, 55, 57, 60, 61, 69, 83, 89, 91, 92, 94, 95, 99, 100, 101, 111, 112]
flutter_patient_id = [19, 23, 26, 65, 76, 81, 102, 103, 104, 105, 107, 109, 110, 113, 114]

for data_id in range(len(clinical_file_paths)):
    file_path = clinical_file_paths[data_id]
    name_prefix = file_path.stem.replace('_carto_catheter_processed', '')
    patient_id = int(name_prefix.split('_', 1)[0])

    if patient_id in focal_patient_id:
        map_type = 'focal'
    elif patient_id in flutter_patient_id:
        map_type = 'flutter'

    output_path = parameters['processed_clinical_data'] / f'{name_prefix}_clinical_data.npz'

    if not output_path.exists() and ((patient_id in focal_patient_id) or (patient_id in flutter_patient_id)):
        print(f'{name_prefix}, {data_id} of [0, {len(clinical_file_paths)}]')
    else:
        print(f'already processed {name_prefix}, {data_id} of [0, {len(clinical_file_paths)}]')
        continue

    # load the processed and original clinical data
    # ------------------------------
    clinical_data_processed = modules.utility.load_npz_with_numpy2_pickle_compatibility(file_path, allow_pickle=True)

    file_path_2 = file_path.with_name(file_path.name.replace('_processed', ''))
    clinical_data_original = modules.utility.load_npz_with_numpy2_pickle_compatibility(file_path_2, allow_pickle=True)

    # electrode positions
    electrode_positions = clinical_data_processed['electrode_positions'] # (n_segment, n_electrode, 3)
    electrode_positions = electrode_positions.reshape(-1, 3) # (total_electrodes, 3)

    # activation times
    activation_times = np.asarray(clinical_data_processed['mapping_electrogram_unipolar_activation_within_woi'].tolist()).reshape(-1) # (total_electrodes,) 
    activation_times = np.where(activation_times == 0, np.nan, activation_times)

    # electrogram 
    electrogram = clinical_data_original['mapping_electrogram_unipolar'] # (n_segment, 2500, n_electrode)
    n_segment, n_time, n_electrode = electrogram.shape
    electrogram = electrogram.transpose(0, 2, 1).reshape(-1, n_time) # (total_electrodes, n_time)

    electrogram_qrs_subtracted = clinical_data_processed['mapping_electrogram_unipolar_qrs_subtracted']
    electrogram_qrs_subtracted = electrogram_qrs_subtracted.transpose(0, 2, 1).reshape(-1, n_time) # (total_electrodes, n_time)

    # clean up data
    # ------------------------------
    # remove those nan activation_times, and the associated electrogram, electrogram_qrs_subtracted, electrode_positions
    valid_activation_times = ~np.isnan(activation_times)
    activation_times = activation_times[valid_activation_times]
    electrogram = electrogram[valid_activation_times]
    electrogram_qrs_subtracted = electrogram_qrs_subtracted[valid_activation_times]
    electrode_positions = electrode_positions[valid_activation_times]
    
    # remove those of small peak-to-peak electrogram_qrs_subtracted
    minimum_peak_to_peak = 1 # unit: mV
    valid_peak_to_peak = (np.ptp(electrogram_qrs_subtracted, axis=1) >= minimum_peak_to_peak)
    activation_times = activation_times[valid_peak_to_peak]
    electrogram = electrogram[valid_peak_to_peak]
    electrogram_qrs_subtracted = electrogram_qrs_subtracted[valid_peak_to_peak]
    electrode_positions = electrode_positions[valid_peak_to_peak]

    # grab data within the window of interest
    # ------------------------------
    # electrogram window of interest
    egm_length = 500
    woi_start = int(np.min(activation_times))
    woi_end = int(woi_start + egm_length) # unit: ms

    # shift the electrogram to start with the earliest activation. because the focal simulation was like that
    activation_times = activation_times - woi_start
    electrogram = electrogram[:,woi_start:woi_end]
    electrogram_qrs_subtracted = electrogram_qrs_subtracted[:,woi_start:woi_end]

    debug_plot = 1
    if debug_plot == 1:
        # plot some electrograms with their activation markers
        modules.clinical_data_plots.electrogram_and_activation(activation_times, electrogram, egm_length, electrogram_qrs_subtracted, file_path, parameters)

    debug_plot = 1
    if debug_plot == 1:
        # plot electrodes colored by activation time
        modules.clinical_data_plots.electrode_positions_and_activation_color(electrode_positions, activation_times, file_path, parameters, 'electrode', map_type)

    # project electrode to voxel2mm 
    # NOTE: 
    # not all voxels will have an electrode assigned to them
    # not all electrodes will be prjected to a voxel2mm
    # ------------------------------
    file_path_3 = parameters['mesh_npz'] / f'{name_prefix}_mesh.npz'
    geometry = modules.utility.load_npz_with_numpy2_pickle_compatibility(file_path_3, allow_pickle=True)
    voxel_id_of_voxel2mm = geometry['voxel_id_of_voxel2mm'] 
    voxel2mm = geometry['voxel'][voxel_id_of_voxel2mm,:]
    n_voxel = voxel2mm.shape[0]

    # vertex normal of the trianguler mesh
    vertex = np.asarray(geometry['vertex'], dtype=np.float64)
    face = np.asarray(geometry['face'], dtype=np.int64)

    face_vertices = vertex[face]
    face_normals = np.cross(
        face_vertices[:, 1] - face_vertices[:, 0],
        face_vertices[:, 2] - face_vertices[:, 0],
    )

    vertex_normals = np.zeros_like(vertex)
    np.add.at(vertex_normals, face[:, 0], face_normals)
    np.add.at(vertex_normals, face[:, 1], face_normals)
    np.add.at(vertex_normals, face[:, 2], face_normals)

    normal_lengths = np.linalg.norm(vertex_normals, axis=1) # values are >= 0
    valid_normals = normal_lengths > 0 # avoid division by zero when normalizing vertex normals
    vertex_normals[valid_normals] /= normal_lengths[valid_normals, None]

    # for each voxel2mm, find its nearest vertex
    from scipy.spatial import cKDTree
    tree = cKDTree(vertex)
    _, vertex_id_of_voxel = tree.query(voxel2mm, k=1)

    # voxel2mm normals will be assigned based on the vertex normals of the corresponding vertices
    voxel_normals = vertex_normals[vertex_id_of_voxel]

    # for each voxel2mm, find an electrode only if there is electrode(s) along the "geometry's surface normal of that voxel2mm", and find the closest such electrode if there are many.
    electrode_id_of_voxel = np.full(n_voxel, np.nan)
    pair_distance_squared_of_voxel = np.full(n_voxel, np.inf, dtype=np.float64)
    ray_tolerance = 1
    normal_distance_threshold = 10
    for voxel_id, (point, normal) in enumerate(zip(voxel2mm, voxel_normals)):
        if not np.isfinite(normal).all():
            continue

        normal_length = np.linalg.norm(normal)
        if normal_length == 0:
            continue
        normal = normal / normal_length

        displacement = electrode_positions - point
        longitudinal = displacement @ normal
        perpendicular = np.linalg.norm(
            displacement - longitudinal[:, None] * normal[None, :],
            axis=1,
        )

        candidate_ids = np.flatnonzero(
            (perpendicular <= ray_tolerance)
            & (np.abs(longitudinal) <= normal_distance_threshold)
        )
        if candidate_ids.size == 0:
            continue

        closest_id = candidate_ids[np.argmin(perpendicular[candidate_ids] ** 2 + longitudinal[candidate_ids] ** 2)]

        electrode_id_of_voxel[voxel_id] = closest_id
        pair_distance_squared_of_voxel[voxel_id] = (perpendicular[closest_id] ** 2 + longitudinal[closest_id] ** 2)


    assigned_voxels = np.flatnonzero(np.isfinite(electrode_id_of_voxel))
    ordered_voxels = assigned_voxels[
        np.lexsort((
            assigned_voxels,
            pair_distance_squared_of_voxel[assigned_voxels],
            electrode_id_of_voxel[assigned_voxels],
        ))
    ]
    ordered_electrode_ids = electrode_id_of_voxel[ordered_voxels]
    duplicate_electrode_assignments = np.zeros(ordered_voxels.size, dtype=bool)
    duplicate_electrode_assignments[1:] = (
        ordered_electrode_ids[1:] == ordered_electrode_ids[:-1]
    )
    voxels_to_unassign = ordered_voxels[duplicate_electrode_assignments]
    electrode_id_of_voxel[voxels_to_unassign] = np.nan
    pair_distance_squared_of_voxel[voxels_to_unassign] = np.inf

    debug_plot = 1
    if debug_plot == 1:
        # show electrodes in gray, the associated voxels in black, and draw a line linking the electrode-voxel2mm pairs
        modules.clinical_data_plots.electrode_voxel_mapping(electrode_id_of_voxel, voxel2mm, electrode_positions, parameters, file_path, geometry)

    # voxel2mm_id_of_electrode: shape (n_electrode,), for each electrode, store the voxel2mm id that it is assigned to, or NaN if unassigned
    voxel2mm_id_of_electrode = np.full(electrode_positions.shape[0], np.nan)
    paired_voxel_ids = np.flatnonzero(np.isfinite(electrode_id_of_voxel))
    voxel2mm_id_of_electrode[electrode_id_of_voxel[paired_voxel_ids].astype(np.int64)] = paired_voxel_ids

    debug_plot = 1
    if debug_plot == 1:
        # show electrode voxels in color and all other voxels in gray
        mapped_electrodes = np.isfinite(voxel2mm_id_of_electrode)
        mapped_voxel_ids = voxel2mm_id_of_electrode[mapped_electrodes].astype(np.int64)
        activation_times_on_voxels = np.full(n_voxel, np.nan)
        activation_times_on_voxels[mapped_voxel_ids] = activation_times[mapped_electrodes]
        modules.clinical_data_plots.electrode_positions_and_activation_color(voxel2mm, activation_times_on_voxels, file_path, parameters, 'voxel', map_type)

    # interpolate activation times to all voxels
    # ------------------------------
    activation_time_interpolated = interpolate_voxel_field(activation_times, voxel2mm, voxel2mm_id_of_electrode, map_type)

    debug_plot = 1
    if debug_plot == 1:
        # show interpolated map on all voxels
        modules.clinical_data_plots.electrode_positions_and_activation_color(voxel2mm, activation_time_interpolated, file_path, parameters, 'voxel_interpolated', map_type)

    # save the variable
    # ------------------------------
    processed_clinical_data = {}
    processed_clinical_data['cycle_length'] = clinical_data_processed['cycle_length']  # recording median in ms
    processed_clinical_data['electrode_positions'] = electrode_positions # of electrodes
    processed_clinical_data['activation_times'] = activation_times # of electrodes
    processed_clinical_data['electrogram'] = electrogram # of electrodes
    processed_clinical_data['electrogram_qrs_subtracted'] = electrogram_qrs_subtracted # of electrodes
    processed_clinical_data['voxel2mm_id_of_electrode'] = voxel2mm_id_of_electrode
    processed_clinical_data['activation_time_interpolated'] = activation_time_interpolated # of all voxels
    
    np.savez(output_path, **processed_clinical_data)

#%%
print('done')
