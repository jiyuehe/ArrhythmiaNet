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
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
import sys
from pathlib import Path
from .utility import ensure_result_folder, match_parent_owner

COMMON_DIR = Path('/home/j/Documents/box/codes/common')
sys.path.insert(0, str(COMMON_DIR))
import common

CAMERA_ELEV = np.deg2rad(70)
CAMERA_AZIM = np.deg2rad(-70)
CAMERA_EYE = {
    'x': 2.2 * np.cos(CAMERA_ELEV) * np.cos(CAMERA_AZIM),
    'y': 2.2 * np.cos(CAMERA_ELEV) * np.sin(CAMERA_AZIM),
    'z': 2.2 * np.sin(CAMERA_ELEV),
}

_SYNC_CAMERAS = """
const plot = document.getElementById('{plot_id}');
const scenes = ['scene', 'scene2', 'scene3'];
// Plotly can emit an empty camera event before applying the first movement.
let activeScene;
for (const name of scenes) {
    const container = plot._fullLayout[name]._scene.container;
    const select = () => { activeScene = name; };
    container.addEventListener('pointerdown', select);
    container.addEventListener('wheel', select, {capture: true, passive: true});
}

let frame;
function syncCamera(update) {
    const changed = scenes.filter(name => update[name + '.camera']);
    // Ignore our own synchronized update and unrelated layout changes.
    if (changed.length > 1 || (!changed.length && Object.keys(update).length)) return;
    const source = changed[0] || activeScene;
    if (!source) return;
    cancelAnimationFrame(frame);
    frame = requestAnimationFrame(() => {
        const camera = plot._fullLayout[source]._scene.getCamera();
        const cameras = {};
        for (const name of scenes) cameras[name + '.camera'] = camera;
        Plotly.relayout(plot, cameras);
    });
}
plot.on('plotly_relayouting', syncCamera);
plot.on('plotly_relayout', syncCamera);
"""


def _voxel_surface(nodes, measured=None):
    """Return exposed faces, including measured voxels behind translucent ones."""
    steps = np.concatenate([np.diff(np.unique(axis)) for axis in nodes.T])
    spacing = steps.min() if steps.size else 1.0
    # Pad the grid so that neighbours outside the mesh are always empty.
    grid = np.rint((nodes - nodes.min(axis=0)) / spacing).astype(int) + 1
    # Draw faces towards a lower layer (empty space, atrium, electrode).
    layers = np.zeros(grid.max(axis=0) + 2, dtype=np.uint8)
    layers[tuple(grid.T)] = 1
    if measured is not None:
        layers[tuple(grid[measured].T)] = 2
    levels = layers[tuple(grid.T)]

    faces = []
    voxel_ids = []
    axes = np.eye(3, dtype=int)
    for axis in range(3):
        for sign in (-1, 1):
            normal = sign * axes[axis]
            visible = np.flatnonzero(levels > layers[tuple((grid + normal).T)])
            # Order the four corners so the triangles face outwards.
            u = axes[(axis + 1) % 3]
            v = sign * axes[(axis + 2) % 3]
            corners = normal + np.array([-u - v, u - v, u + v, -u + v])
            faces.append(nodes[visible, None, :] + corners * (spacing / 2))
            voxel_ids.append(visible)
    return np.concatenate(faces), np.concatenate(voxel_ids)


def save_map_comparison(nodes, electrode_times, interpolated, prediction, map_type, output_path):
    """Save linked views of electrode measurements, conventional interpolation and prediction."""
    fig = make_subplots(
        rows=1, cols=3, specs=[[{'type': 'scene'} for _ in range(3)]],
        horizontal_spacing=0.01,
    )
    surface = _voxel_surface(nodes)
    electrode_surface = _voxel_surface(nodes, np.isfinite(electrode_times))
    color_map = {
        'focal': common.convert_value_to_red_blue,
        'flutter': common.convert_value_to_red_magenta,
    }[map_type]
    for col, values in enumerate((electrode_times, interpolated, prediction), start=1):
        faces, voxel_ids = electrode_surface if col == 1 else surface
        values = np.asarray(values).ravel()
        finite = values[np.isfinite(values)]
        if finite.size:
            low, high = finite.min(), finite.max()
            colors = color_map(values, low, high if high > low else low + 1, low - 0.1)
        else:
            colors = np.full((values.size, 3), 0.5)
        face_colors = colors[voxel_ids]
        missing = np.all(face_colors == 0.5, axis=1)
        for selected, opacity in ((missing, 0.15), (~missing, 1.0)):
            if not selected.any():
                continue
            vertices = faces[selected].reshape(-1, 3)
            # Split each square into two triangles of the same color.
            quads = np.arange(len(vertices)).reshape(-1, 4)
            triangles = quads[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
            rgb = np.rint(face_colors[selected] * 255).astype(int)
            trace = go.Mesh3d(
                x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2],
                i=triangles[:, 0], j=triangles[:, 1], k=triangles[:, 2],
                facecolor=np.repeat([f'rgb({r},{g},{b})' for r, g, b in rgb], 2),
                opacity=opacity, flatshading=True, showscale=False,
            )
            if col == 1:
                if opacity == 1:
                    trace.customdata = np.repeat(values[voxel_ids[selected]], 4)
                    trace.hovertemplate = 'Activation: %{customdata:.2f} ms<extra></extra>'
                else:
                    trace.hoverinfo = 'skip'
            fig.add_trace(trace, row=1, col=col)

    lower = surface[0].min(axis=(0, 1))
    upper = surface[0].max(axis=(0, 1))
    fig.update_scenes(
        xaxis=dict(visible=False, range=[lower[0], upper[0]]),
        yaxis=dict(visible=False, range=[lower[1], upper[1]]),
        zaxis=dict(visible=False, range=[lower[2], upper[2]]),
        aspectmode='data', dragmode='orbit', camera=dict(eye=CAMERA_EYE),
    )
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), showlegend=False)
    ensure_result_folder(output_path.parent)
    html_path = output_path.with_suffix('.html')
    fig.write_html(html_path, post_script=_SYNC_CAMERAS)
    match_parent_owner(html_path)
    fig.write_image(output_path, width=1530, height=500, scale=2)
    common.crop_image(output_path)
    match_parent_owner(output_path)


#%%
def electrogram_and_activation(activation_times, electrogram, n_time, electrogram_qrs_subtracted, file_path, parameters):
    # plot some electrograms with their activation markers
    valid_ids = np.flatnonzero(np.isfinite(activation_times))
    if valid_ids.size:
        selected_ids = valid_ids[np.linspace(0, valid_ids.size - 1, 3, dtype=int)]
    else:
        selected_ids = np.linspace(0, electrogram.shape[0] - 1, 3, dtype=int)

    electrogram_fig = make_subplots(
        rows=len(selected_ids),
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
    )
    time = np.arange(n_time)
    for row, electrode_id in enumerate(selected_ids):
        activation_time = activation_times[electrode_id]
        electrogram_fig.add_trace(
            go.Scatter(
                x=time,
                y=electrogram[electrode_id],
                name='Original',
                line={'color': 'royalblue', 'width': 8},
                legendgroup='original',
                showlegend=row == 0,
            ),
            row=row + 1,
            col=1,
        )
        electrogram_fig.add_trace(
            go.Scatter(
                x=time,
                y=electrogram_qrs_subtracted[electrode_id],
                name='QRS subtracted',
                line={'color': 'darkorange', 'width': 8},
                legendgroup='qrs_subtracted',
                showlegend=row == 0,
            ),
            row=row + 1,
            col=1,
        )

        # add a vertical line at the activation time
        # if np.isfinite(activation_time):
        #     electrogram_fig.add_vline(
        #         x=activation_time,
        #         line={'color': 'red', 'dash': 'dash', 'width': 1},
        #         row=row + 1,
        #         col=1,
        #     )
    electrogram_fig.update_xaxes(
        showgrid=False,
        zeroline=False,
        showticklabels=False,
    )
    electrogram_fig.update_yaxes(showgrid=False, zeroline=False, showticklabels=False)
    electrogram_fig.update_layout(
        showlegend=False,
        height=300 * len(selected_ids),
        template='plotly_white',
    )

    figure_stem = file_path.stem.replace('_processed', '')
    electrogram_fig.write_html(
        parameters['processed_clinical_data'] / f'{figure_stem}_electrograms.html'
    )
    electrogram_fig.write_image(
        parameters['processed_clinical_data'] / f'{figure_stem}_electrograms.png',
        width=1200,
        height=300 * len(selected_ids),
    )
    common.crop_image(parameters['processed_clinical_data'] / f'{figure_stem}_electrograms.png')

def electrode_positions_and_activation_color(
    electrode_positions,
    activation_times,
    file_path,
    parameters,
    suffix,
    map_type
):
    # plot electrode positions colored by activation time
    valid_positions = np.isfinite(electrode_positions).all(axis=1)
    valid_activation = np.isfinite(activation_times) & valid_positions
    activation_fig = go.Figure()
    voxel_ids = np.flatnonzero(valid_positions)
    voxel_colors = np.full(voxel_ids.size, 'lightgray', dtype=object)
    point_label = 'Electrode' if suffix == 'electrode' else 'Voxel'
    voxel_text = [
        f'{point_label} {point_id}<br>No activation time'
        for point_id in voxel_ids
    ]
    if valid_activation.any():
        activation_values = activation_times[valid_activation]
        data_min = activation_values.min()
        data_max = activation_values.max()
        data_threshold = data_min - 0.01

        if map_type == 'focal':
            mapped_colors = common.convert_value_to_red_blue(
                activation_times,
                data_min,
                data_max,
                data_threshold,
            )
        elif map_type == 'flutter':
            mapped_colors = common.convert_value_to_red_magenta(
                activation_times,
                data_min,
                data_max,
                data_threshold,
            )

        marker_colors = [
            f'rgb({red},{green},{blue})'
            for red, green, blue in np.rint(
                mapped_colors[valid_activation] * 255
            ).astype(int)
        ]

        activation_ids = np.flatnonzero(valid_activation)
        positions_in_voxels = np.searchsorted(voxel_ids, activation_ids)
        voxel_colors[positions_in_voxels] = marker_colors
        for position, point_id, activation_time in zip(
            positions_in_voxels,
            activation_ids,
            activation_values,
        ):
            voxel_text[position] = (
                f'{point_label} {point_id}<br>Activation: '
                f'{activation_time:.2f} ms'
            )

    if voxel_ids.size:
        # plotly marker sizes are in screen pixels, so construct 2 mm cubes in data space.
        cube_corners = np.array([
            [-1, -1, -1],
            [1, -1, -1],
            [1, 1, -1],
            [-1, 1, -1],
            [-1, -1, 1],
            [1, -1, 1],
            [1, 1, 1],
            [-1, 1, 1],
        ])
        cube_triangles = np.array([
            [0, 2, 1], [0, 3, 2],
            [4, 5, 6], [4, 6, 7],
            [0, 1, 5], [0, 5, 4],
            [1, 2, 6], [1, 6, 5],
            [2, 3, 7], [2, 7, 6],
            [3, 0, 4], [3, 4, 7],
        ])
        has_activation = valid_activation[voxel_ids]
        for selected, opacity in ((~has_activation, 0.15 if suffix in ('voxel', 'voxel_interpolated') else 1.0),
                                  (has_activation, 1.0)):
            selected_ids = voxel_ids[selected]
            if not selected_ids.size:
                continue
            voxel_vertices = (
                electrode_positions[selected_ids, None, :] + cube_corners[None, :, :]
            ).reshape(-1, 3)
            voxel_faces = (
                cube_triangles[None, :, :] + 8 * np.arange(selected_ids.size)[:, None, None]
            ).reshape(-1, 3)
            activation_fig.add_trace(
                go.Mesh3d(
                    x=voxel_vertices[:, 0],
                    y=voxel_vertices[:, 1],
                    z=voxel_vertices[:, 2],
                    i=voxel_faces[:, 0],
                    j=voxel_faces[:, 1],
                    k=voxel_faces[:, 2],
                    facecolor=np.repeat(voxel_colors[selected], cube_triangles.shape[0]),
                    opacity=opacity,
                    flatshading=True,
                    name=f'{point_label} voxels',
                    text=np.repeat(np.asarray(voxel_text)[selected], cube_corners.shape[0]),
                    hovertemplate='%{text}<extra></extra>',
                )
            )

    activation_fig.update_layout(
        dragmode='orbit',
        showlegend=False,
        scene={
            'aspectmode': 'data',
            'camera': {'eye': CAMERA_EYE},
            'xaxis': {'visible': False},
            'yaxis': {'visible': False},
            'zaxis': {'visible': False},
        },
        template='plotly_white',
    )
    figure_stem = file_path.stem.replace('_carto_catheter_processed', '')
    activation_fig.write_html(
        parameters['processed_clinical_data'] / f'{figure_stem}_activation_map_{suffix}.html'
    )
    activation_fig.write_image(
        parameters['processed_clinical_data'] / f'{figure_stem}_activation_map_{suffix}.png',
        width=1200,
        height=900,
    )
    common.crop_image(parameters['processed_clinical_data'] / f'{figure_stem}_activation_map_{suffix}.png')

def electrode_voxel_mapping(electrode_id_on_voxel, voxel_points, electrode_positions, parameters, file_path, geometry):
    # show electrodes in gray, the associated voxels in black, and draw a line linking the electrode-voxel pairs
    paired_voxel_ids = np.flatnonzero(np.isfinite(electrode_id_on_voxel))
    paired_electrode_ids = electrode_id_on_voxel[paired_voxel_ids].astype(np.int64)

    valid_pairs = (
        np.isfinite(voxel_points[paired_voxel_ids]).all(axis=1)
        & np.isfinite(electrode_positions[paired_electrode_ids]).all(axis=1)
    )
    paired_voxel_ids = paired_voxel_ids[valid_pairs]
    paired_electrode_ids = paired_electrode_ids[valid_pairs]

    voxel_pair_points = voxel_points[paired_voxel_ids]
    electrode_pair_points = electrode_positions[paired_electrode_ids]

    mapping_fig = go.Figure()
    mesh_vertices = np.asarray(geometry['vertex'])
    mesh_faces = np.asarray(geometry['face'])
    mapping_fig.add_trace(
        go.Mesh3d(
            x=mesh_vertices[:, 0],
            y=mesh_vertices[:, 1],
            z=mesh_vertices[:, 2],
            i=mesh_faces[:, 0],
            j=mesh_faces[:, 1],
            k=mesh_faces[:, 2],
            name='Refined mesh',
            color='lightgray',
            opacity=0.15,
            hoverinfo='skip',
        )
    )

    mapping_fig.add_trace(
        go.Scatter3d(
            x=electrode_positions[:, 0],
            y=electrode_positions[:, 1],
            z=electrode_positions[:, 2],
            mode='markers',
            name='Electrodes',
            marker={'size': 3, 'color': 'blue'},
        )
    )

    if paired_voxel_ids.size:
        mapping_fig.add_trace(
            go.Scatter3d(
                x=voxel_pair_points[:, 0],
                y=voxel_pair_points[:, 1],
                z=voxel_pair_points[:, 2],
                mode='markers',
                name='Associated voxels',
                marker={'size': 3, 'color': 'black'},
            )
        )

        line_x = []
        line_y = []
        line_z = []
        for electrode_point, voxel_point in zip(
            electrode_pair_points,
            voxel_pair_points,
        ):
            line_x.extend([electrode_point[0], voxel_point[0], None])
            line_y.extend([electrode_point[1], voxel_point[1], None])
            line_z.extend([electrode_point[2], voxel_point[2], None])

        mapping_fig.add_trace(
            go.Scatter3d(
                x=line_x,
                y=line_y,
                z=line_z,
                mode='lines',
                name='Electrode-voxel links',
                line={'color': 'steelblue', 'width': 2},
                hoverinfo='skip',
            )
        )

    mapping_fig.update_layout(
        dragmode='orbit',
        showlegend=False,
        scene={
            'aspectmode': 'data',
            'camera': {'eye': CAMERA_EYE},
            'xaxis': {'visible': False},
            'yaxis': {'visible': False},
            'zaxis': {'visible': False},
        },
        template='plotly_white',
    )

    figure_stem = file_path.stem.replace('_carto_catheter_processed', '')
    mapping_fig.write_html(
        parameters['processed_clinical_data'] / f'{figure_stem}_electrode_voxel_mapping.html'
    )
    mapping_fig.write_image(
        parameters['processed_clinical_data'] / f'{figure_stem}_electrode_voxel_mapping.png',
        width=1200,
        height=900,
    )
    common.crop_image(parameters['processed_clinical_data'] / f'{figure_stem}_electrode_voxel_mapping.png')
