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

import os
import numpy as np
import torch
import sys
import matplotlib.pyplot as plt

from pathlib import Path
from typing import NamedTuple, Optional
COMMON_DIR = Path('/home/j/Documents/box/codes/common')
sys.path.insert(0, str(COMMON_DIR))
import common

try:
    import MinkowskiEngine as ME
except ImportError:
    ME = None


def match_parent_owner(path):
    """Keep root-created Docker outputs writable by the bind mount's owner."""
    if not hasattr(os, 'geteuid') or os.geteuid() != 0:
        return
    parent = path.parent.stat()
    if parent.st_uid != 0 and path.lstat().st_uid == 0:
        os.chown(path, parent.st_uid, parent.st_gid, follow_symlinks=False)


def ensure_result_folder(folder):
    """Create missing output directories with the same owner as their parent."""
    if not folder.parent.exists():
        ensure_result_folder(folder.parent)
    folder.mkdir(exist_ok=True)
    match_parent_owner(folder)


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


def _write_train_validation_test_split(data_folder_simulation, split_file_path):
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


def categorize_files_into_train_validation_test(data_folder_simulation, train_predict_flag):
    """Generate a new patient split for training and reuse the saved split for prediction."""
    split_file_path = data_folder_simulation / 'train_validation_test_file_names.txt'
    if train_predict_flag == 1:
        _write_train_validation_test_split(data_folder_simulation, split_file_path)

    with open(split_file_path, 'r') as f:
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

def sample_training_electrodes(node, available, arrhythmia_flag, rng=np.random):
    n = len(node)
    flutter = arrhythmia_flag == 1
    if flutter:
        drop_fraction = rng.uniform(0.60, 0.95) # random electrode removal 60-95%
        hole_count_range = (3, 15)
        hole_radius_range = (3, 15) # 6-30 mm
    else:
        drop_fraction = 0.60
        hole_count_range = (5, 9)
        hole_radius_range = (4, 7) # 8-14 mm

    keep = np.ones(n, dtype=bool)
    keep[rng.choice(n, int(drop_fraction * n), replace=False)] = False
    if flutter:
        keep &= available

    # Leave holes in the sampled surface. One grid step represents 2 mm.
    n_holes = rng.randint(hole_count_range[0], hole_count_range[1] + 1)
    candidates = np.flatnonzero(keep)
    centers = rng.choice(candidates, min(n_holes, len(candidates)), replace=False)
    for center in centers:
        radius = rng.randint(hole_radius_range[0], hole_radius_range[1] + 1)
        distance = np.linalg.norm(node[candidates] - node[center], axis=1)
        keep[candidates[distance <= radius]] = False

    # Add a few densely sampled patches.
    n_patches = rng.randint(3, 10)
    candidates = np.flatnonzero(available) if flutter else np.arange(n)
    centers = rng.choice(candidates, min(n_patches, len(candidates)), replace=False)
    for center in centers:
        radius = rng.randint(2, 4)
        keep |= np.linalg.norm(node - node[center], axis=1) <= radius

    if flutter:
        # Bound final coverage relative to the whole mesh after holes and patches.
        keep &= available
        lower = min(int(np.ceil(0.04 * n)), len(candidates))
        upper = max(lower, int(0.40 * n))
        count = keep.sum()
        if count < lower:
            extra = rng.choice(np.flatnonzero(available & ~keep), lower - count, replace=False)
            keep[extra] = True
        elif count > upper:
            excess = rng.choice(np.flatnonzero(keep), count - upper, replace=False)
            keep[excess] = False
    return keep

class PreparedSample(NamedTuple):
    node: np.ndarray
    signals: np.ndarray  # (nodes, time), normalized, before electrode masking
    target: np.ndarray   # (nodes, output channels)
    available: np.ndarray
    cycle_length_ms: Optional[float] = None
    time_step: int = 1


class SimulationCache:
    """CPU arrays for one training run. Keep the first samples that fit the RAM budget."""

    def __init__(self, max_gib):
        self.max_bytes = int(max_gib * 1024**3)
        self.used_bytes = 0
        self.samples = {}

    def get(self, file_name, name_prefix, parameters, arrhythmia_flag):
        key = (file_name, parameters.get('egm_window', 'activation'))
        if key in self.samples:
            return self.samples[key]

        sample = _prepare_sample(file_name, name_prefix, parameters, 0, arrhythmia_flag)
        size = sum(array.nbytes for array in sample if isinstance(array, np.ndarray))
        if self.used_bytes + size <= self.max_bytes:
            self.samples[key] = sample
            self.used_bytes += size
        return sample


_TAPER_DURATION_MS = 10


def _cosine_taper(elapsed_ms):
    """Stay at one until the taper starts, then fall to zero over 10 ms."""
    taper_fraction = np.clip(elapsed_ms / _TAPER_DURATION_MS, 0, 1)
    return 0.5 * (1 + np.cos(np.pi * taper_fraction))


def window_around_activation(x, activation_times):
    """Keep _TAPER_DURATION_MS ms on either side of each activation, then taper both edges."""
    distance = np.abs(np.arange(x.shape[0])[:, None] - activation_times[None, :])
    window = _cosine_taper(distance - _TAPER_DURATION_MS)
    window[:, ~np.isfinite(activation_times)] = 0
    return normalize_to_unit_interval(x * window)


_CYCLE_TAPER_FRACTION = 0.7


def window_by_cycle_length(x, cycle_length_ms, time_step=1):
    """Keep one cycle from the start of the cropped EGM, then taper all nodes together."""
    if not np.isfinite(cycle_length_ms) or cycle_length_ms <= 0:
        raise ValueError('Expected a positive, finite median cycle length in ms')
    time_ms = np.arange(x.shape[0]) * time_step
    window = _cosine_taper(time_ms - cycle_length_ms * _CYCLE_TAPER_FRACTION)
    return normalize_to_unit_interval(x * window[:, None])


def _simulation_cycle_length(simulation, file_name, arrhythmia_flag):
    """Use the median over the full simulation mesh, before electrode sampling."""
    if 'cycle_length' in simulation.files:
        return simulation['cycle_length'].item()
    if 'cycle_length_voxel' not in simulation.files:
        if arrhythmia_flag == 0:
            return None  # Single-beat focal simulations use the activation window.
        raise ValueError(f'Missing cycle length in {file_name}')

    lengths = simulation['cycle_length_voxel']
    valid = lengths[np.isfinite(lengths) & (lengths > 0)]
    if not valid.size:
        raise ValueError(f'No valid cycle lengths in {file_name}')
    return np.median(valid)


def _clinical_cycle_length(clinical, name_prefix, parameters):
    if 'cycle_length' in clinical:
        return clinical['cycle_length'].item()

    # Older clinical exports predate the cycle_length field.
    source = parameters['data_folder_patient'] / (name_prefix + '_carto_catheter_processed.npz')
    with np.load(source, allow_pickle=False) as catheter:
        return catheter['cycle_length'].item()


def _prepare_sample(file_name, name_prefix, parameters, data_type, arrhythmia_flag):
    window_method = parameters.get('egm_window', 'activation')
    cycle_length = None
    time_step = parameters['time_step'] if data_type == 0 else 1
    mesh_path = parameters['data_folder_mesh'] / (name_prefix + '_mesh.npz')
    with np.load(mesh_path, allow_pickle=False) as mesh:
        voxel2mm = mesh['voxel2mm_1mm_spacing']
        voxel_ids = mesh['voxel_id_of_voxel2mm']
    node = voxel2mm - np.round(voxel2mm.mean(axis=0)).astype(int)

    if data_type == 0:  # simulation
        folder = parameters['data_folder_simulation']
        with np.load(folder / file_name, allow_pickle=False) as simulation:
            activation_times = simulation['lat_voxel'][voxel_ids].astype(np.float32)
            if window_method == 'cycle_length':
                cycle_length = _simulation_cycle_length(simulation, file_name, arrhythmia_flag)

        egm_file = file_name.replace('_simulation_results_', '_electrogram_results_')
        time_slice = slice(parameters['t_start'], parameters['t_end'], time_step)
        with np.load(folder / egm_file, allow_pickle=False) as electrograms:
            x = electrograms['electrogram_unipolar'][time_slice, :] # (time, voxels), time is already trimmed to the desired range
    else:  # clinical
        path = parameters['data_folder_processed_clinical'] / (name_prefix + '_clinical_data.npz')
        clinical = load_npz_with_numpy2_pickle_compatibility(path, allow_pickle=True)
        activation_times = clinical['activation_time_interpolated']
        if window_method == 'cycle_length':
            cycle_length = _clinical_cycle_length(clinical, name_prefix, parameters)
        egm = clinical['electrogram_qrs_subtracted'].T
        mapped_ids = np.asarray(clinical['voxel2mm_id_of_electrode'])
        mapped = np.isfinite(mapped_ids)
        x = np.zeros((egm.shape[0], len(node)))
        x[:, mapped_ids[mapped].astype(np.int64)] = egm[:, mapped]

    normalized = normalize_to_unit_interval(activation_times)
    if arrhythmia_flag == 0:  # focal
        target = normalized[:, None]
    else:  # flutter
        phase = 2 * np.pi * normalized
        missing = ~np.isfinite(activation_times)
        target = np.stack((np.sin(phase), np.cos(phase), missing), axis=1)
        target[missing, :2] = np.nan

    if cycle_length is None:
        signals = window_around_activation(x, activation_times)
    else:
        signals = window_by_cycle_length(x, cycle_length, time_step)
        signals[:, ~np.isfinite(activation_times)] = 0
    available = np.any(signals > 0, axis=0)
    return PreparedSample(node, np.ascontiguousarray(signals.T), target, available, cycle_length, time_step)


def load_input_and_target(start_idx, end_idx, file_names, name_prefixes, parameters, data_type,
                          arrhythmia_flag, train_predict_flag, simulation_cache=None, validation_rng=None,
                          electrode_masks=None, save_input_egms=False):
    device = parameters['device']
    sample_electrodes = data_type == 0
    multiple_variants = sample_electrodes and (train_predict_flag == 1 or validation_rng is not None)
    rng = np.random if validation_rng is None else validation_rng
    n_variants = parameters['n_variants'] if multiple_variants else 1
    samples = []
    for i in range(start_idx, end_idx):
        if data_type == 0 and simulation_cache is not None:
            sample = simulation_cache.get(file_names[i], name_prefixes[i], parameters, arrhythmia_flag)
        else:
            sample = _prepare_sample(file_names[i], name_prefixes[i], parameters, data_type, arrhythmia_flag)
        samples.append(sample)

    # Each simulation can have a different node count. Keep all its variants
    # together and give each one its own sparse batch index.
    n_rows = sum(len(sample.node) for sample in samples) * n_variants
    coords = np.empty((n_rows, 4), dtype=np.int32)
    if sample_electrodes:
        source_rows = np.empty(n_rows, dtype=np.int64)
        keep = np.empty(n_rows, dtype=bool)

    offset = 0
    for i, sample in enumerate(samples):
        n_nodes = len(sample.node)
        for variant in range(n_variants):
            start = offset * n_variants + variant * n_nodes
            rows = slice(start, start + n_nodes)
            coords[rows, 0] = i * n_variants + variant
            coords[rows, 1:] = sample.node
            if sample_electrodes:
                source_rows[rows] = np.arange(offset, offset + n_nodes)
                keep[rows] = sample_training_electrodes(sample.node, sample.available, arrhythmia_flag, rng)
                if electrode_masks is not None:
                    electrode_masks.append(keep[rows])

            debug_plot = False
            if debug_plot and sample_electrodes:
                _plot_electrodes(sample.node, keep[rows], file_names[start_idx + i], parameters)
            if debug_plot or save_input_egms:
                mask = keep[rows] if sample_electrodes else None
                stem = Path(file_names[start_idx + i]).stem
                path = _save_input_egms(sample, mask, parameters['result_folder'], stem)

        offset += n_nodes

    # Transfer each full recording only once. Expand and mask on the device,
    # leaving the CPU cache intact even when training on CPU.
    features = torch.cat([torch.from_numpy(s.signals) for s in samples]).to(device)
    targets = torch.cat([torch.from_numpy(s.target) for s in samples]).to(device)
    if sample_electrodes:
        indices = torch.from_numpy(source_rows).to(device)
        features = features.index_select(0, indices)
        features.masked_fill_(~torch.from_numpy(keep).to(device)[:, None], 0)
        targets = targets.index_select(0, indices)

    coordinates = torch.from_numpy(coords).to(device)
    inputs = ME.SparseTensor(features=features, coordinates=coordinates, device=device)
    labels = ME.SparseTensor(features=targets, coordinates=coordinates, device=device)
    return inputs, labels


def _plot_electrodes(node, keep, file_name, parameters):
    electrodes = node[keep]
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

    figure_name = file_name.replace('_simulation_results_', '_electrodes_')
    figure_path = parameters['result_folder'] / f'{figure_name}'
    fig.write_html(str(figure_path.with_suffix('.html')))
    fig.write_image(str(figure_path.with_suffix('.png')), scale=2)
    common.crop_image(str(figure_path.with_suffix('.png')))


def _save_input_egms(sample, mask, folder, stem):
    """Plot only nonzero traces retained for this prediction."""
    eligible = sample.available if mask is None else sample.available & mask
    ids = np.flatnonzero(eligible)
    if ids.size > 10:
        # Keep plot selection independent of simulation electrode sampling.
        ids = np.random.default_rng().choice(ids, size=10, replace=False)

    time_ms = np.arange(sample.signals.shape[1]) * sample.time_step
    fig, ax = plt.subplots(figsize=(12, 8), layout='constrained')
    offsets = np.arange(ids.size)[::-1] * 1.25
    for node_id, offset in zip(ids, offsets):
        ax.plot(time_ms, sample.signals[node_id] + offset, color='#155878', lw=1.1)
    ax.set_yticks(offsets + 0.5, [f'Node {i}' for i in ids])
    if not ids.size:
        ax.text(0.5, 0.5, 'No nonzero input EGMs', transform=ax.transAxes, ha='center')
    if sample.cycle_length_ms is not None:
        start = sample.cycle_length_ms * _CYCLE_TAPER_FRACTION
        end = start + _TAPER_DURATION_MS
        ax.axvspan(start, end, color='#e58929', alpha=0.25,
                   label=f'Cosine taper   {start:g}–{end:g} ms')
        ax.legend(loc='lower right', bbox_to_anchor=(1, 1), frameon=False)
    ax.set_xlim(0, time_ms[-1])
    ax.set_xlabel('Time from window start (ms)')
    ax.set_ylabel('Normalized amplitude (0–1 per trace, vertically offset)')
    ax.set_title(f'{stem}   ·   Input EGMs', loc='left', pad=12)
    ax.grid(axis='x', alpha=0.2)
    path = folder / f'{stem}_input_egms.png'
    fig.savefig(path, dpi=150)
    plt.close(fig)
    match_parent_owner(path)
    return path
