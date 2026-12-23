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
from scipy.interpolate import griddata
from scipy.spatial import cKDTree

try:
    from scipy.spatial import QhullError
except ImportError:  # Older SciPy in the Python 3.7 Minkowski image.
    from scipy.spatial.qhull import QhullError


def interpolate_voxel_field(activation_times, voxel2mm, voxel2mm_id_of_electrode, map_type):
    """Interpolate mapped activation times on voxel coordinates in millimeters."""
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
