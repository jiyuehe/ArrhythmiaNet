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
import os
os.environ.setdefault('OMP_NUM_THREADS', '12') # a setting for MinkowskiEngine
from pathlib import Path
script_dir = os.path.dirname(os.path.abspath(__file__)) # get the path of the current script
import modules
import torch
import numpy as np

torch.cuda.empty_cache() # release unused cached CUDA memory

#%%
# settings
train_predict_flag = 0 # 1: train; 0: predict
testing_data_flag = 1 # 0: simulation data; 1: clinical data
arrhythmia_flag = 1 # 0: focal; 1: flutter
continue_training_flag = 1 # 0: train from scratch; 1: load best_unet_model.pth and continue training

parameters = {}
parameters['batch_size'] = 10 # number of training samples. 1 sample is an electrograms-activation_maps pairs of 1 simulation on 1 geometry
parameters['learning_rate'] = 1e-4 # too small or too big are both bad
parameters['epochs'] = 50 # maximum training epochs. may stop earlier with early stopping
parameters['early_stopping_patience'] = 10 # stop training if no improvement for this many epochs
if arrhythmia_flag == 0:
   parameters['data_folder_simulation'] = Path('/home/j/Desktop/hdd/share_folder/simulation_results/one_focal')
   parameters['result_folder'] = Path(script_dir) / 'result' / 'focal'
   parameters['t_start'] = 0
   parameters['time_step'] = 1
   parameters['n_timepoints'] = 500
   parameters['t_end'] = parameters['t_start'] + parameters['n_timepoints'] * parameters['time_step']
if arrhythmia_flag == 1:
   parameters['data_folder_simulation'] = Path('/home/j/Desktop/hdd/share_folder/simulation_results/flutter')
   parameters['result_folder'] = Path(script_dir) / 'result' / 'flutter'
   parameters['t_start'] = 500
   parameters['time_step'] = 1
   parameters['n_timepoints'] = 500
   parameters['t_end'] = parameters['t_start'] + parameters['n_timepoints'] * parameters['time_step']
parameters['data_folder_mesh'] = Path('/home/j/Desktop/ssd/carto3_data/processed')
parameters['data_folder_patient'] = Path('/home/j/Documents/box/carto3_files/data_npz/good')
parameters['data_folder_processed_clinical'] = Path('/home/j/Desktop/ssd/git/ArrhythmiaNet/result/processed_clinical_data')
parameters['result_folder'].mkdir(exist_ok=True)

#%%
# categorize the data files into training, validation, and test sets
file_names_train, file_names_validation, file_names_test = modules.utility.categorize_files_into_train_validation_test(parameters['data_folder_simulation'])
parameters['file_names_train'] = file_names_train
parameters['file_names_validation'] = file_names_validation
parameters['file_names_test'] = file_names_test

print(f'n_train: {len(file_names_train)}, n_validation: {len(file_names_validation)}, n_test: {len(file_names_test)}')

#%%
# create the U-Net model
parameters['device'] = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

try:
   import MinkowskiEngine as ME # https://nvidia.github.io/MinkowskiEngine/overview.html

   if arrhythmia_flag == 0: # focal
      parameters['model'] = modules.unet_minkowski.MinkowskiUNet(in_channels=parameters['n_timepoints'], out_channels=1, D=3).to(parameters['device']) 
      # D is the dimension of the input data
      # in_channels is n_timepoints channels for the electrogram
      # out_channels is 1 for activation time map
   if arrhythmia_flag == 1: # flutter
      parameters['model'] = modules.unet_minkowski.MinkowskiUNet(in_channels=parameters['n_timepoints'], out_channels=3, D=3, out_activation='sin_cos_mask').to(parameters['device'])
      # out_channels is 3 for of phase map: sin(phase), cos(phase), a mask for non-conductive region due to pulmonary vein isolation

   print(f'model created with {sum(p.numel() for p in parameters["model"].parameters())} parameters')
   # print(parameters['model']) # use print to show model architecture
except ImportError:
   print('MinkowskiEngine is not installed.')

# train the model
if train_predict_flag == 1:
   print('train model')

   if continue_training_flag == 1: # load pre-trained model to continue training
      model_path = parameters['result_folder'] / 'best_unet_model.pth'
      if model_path.is_file():
         parameters['model'].load_state_dict(torch.load(model_path, map_location=parameters['device']))
         print(f'loaded pre-trained model from {model_path}')
      else:
         print(f'pre-trained model not found at {model_path}; training from scratch')

   # train the model
   modules.train_predict.train_model(parameters, arrhythmia_flag, train_predict_flag)

   # plot loss history
   modules.result_analysis.plot_loss_history(parameters['result_folder'])

# predict using the trained model
if train_predict_flag == 0:
   print('model prediction')

   if testing_data_flag == 0: # simulation
      N = len(file_names_test)
      file_names_test = np.array(parameters['file_names_test'])
      if N < len(file_names_test):
         indices = np.linspace(0, len(file_names_test) - 1, N, dtype=int) # uniformly sample N files
         file_names_test = file_names_test[indices]
      prediction_groups = [('simulation', arrhythmia_flag, file_names_test)]
   elif testing_data_flag == 1: # clinical
      file_names_test_sinus_rhythm = [
         '60_2-LA_ACTIVATION', # sinus rhythm
         '89_1-LAFAM SNS', # sinus rhythm
         '90_1-ablation', # sinus rhythm
         '91_2-LA sinus voltage baseline', # sinus rhythm
         '91_2-LA sinus with ablation lesions', # sinus rhythm
         '92_1-la volt', # sinus rhythm
         '94_1-1-ReLA voltage_sinus', # sinus rhythm
         '95_1-SINUS CARTO FINDER', # sinus rhythm
         '99_2-LaFAM_cartofinder_data', # sinus rhythm
         '100_1-LA FAM1', # sinus rhythm
         '101_1-lagood', # sinus rhythm
      ]

      file_names_test_focal = [
         '10_2-LA FAM', # tachycardia
         '16_2-LA FAM', # tachycardia
         '112_6-LA CL 300', # tachycardia
      ]

      file_names_test_flutter = [
         # '19_1-x',
         # '102_2-1-1-ReLA FAM AT',
         '102_2-LA FAM AFL1edit',
         '107_3-LA CL 270',
         '114_1-LA fam afl 250',
         '114_1-LA fam afl 250_pre abl',
      ]

      prediction_groups = [
         (label, flag, [name + '_clinical_data.npz' for name in names])
         for label, flag, names in (
            ('sinus_rhythm', 0, file_names_test_sinus_rhythm),
            ('focal', 0, file_names_test_focal),
            ('flutter', 1, file_names_test_flutter),
         )
      ]

      if not parameters['data_folder_patient'].is_dir():
         raise FileNotFoundError(
            f"Clinical catheter directory is unavailable: {parameters['data_folder_patient']}. "
            "If running in Docker, mount this host directory into the container (see README.md)."
         )

      voxel_counts = []
      for group_label, _, group_file_names in prediction_groups:
         print(f'Clinical data statistics: {group_label}')
         segment_counts = []
         electrode_counts = []
         for file_name in group_file_names:
            name_prefix = file_name[:-len('_clinical_data.npz')]
            catheter_path = parameters['data_folder_patient'] / f'{name_prefix}_carto_catheter_processed.npz'
            with np.load(catheter_path, allow_pickle=False) as catheter_data:
               n_segments = catheter_data['electrode_positions'].shape[0]
            clinical_path = parameters['data_folder_processed_clinical'] / file_name
            with np.load(clinical_path, allow_pickle=False) as clinical_data:
               activation_times = clinical_data['activation_times']
            mesh_path = parameters['data_folder_mesh'] / f'{name_prefix}_mesh.npz'
            with np.load(mesh_path, allow_pickle=False) as mesh_data:
               n_voxels = mesh_data['voxel'].shape[0]
            n_electrodes = np.count_nonzero(np.isfinite(activation_times) & (activation_times != 0))
            segment_counts.append(n_segments)
            electrode_counts.append(n_electrodes)
            voxel_counts.append(n_voxels)
            print(f'{file_name}: {n_segments} catheter recording segments, '
                  f'{n_electrodes} good electrodes, {n_voxels} 1 mm voxels')

         for label, counts in (('Catheter recording segments', segment_counts),
                               ('Good electrodes', electrode_counts)):
            if counts:
               print(f'{label}: {np.mean(counts):.1f} +/- {np.std(counts):.1f} (n={len(counts)}), min {np.min(counts)}, max {np.max(counts)}')
            else:
               print(f'{label}: unavailable (n=0)')

      if voxel_counts:
         print(f'1 mm voxels (all atria): {np.mean(voxel_counts):.1f} +/- {np.std(voxel_counts):.1f} (n={len(voxel_counts)}), min {np.min(voxel_counts)}, max {np.max(voxel_counts)}')
      else:
         print('1 mm voxels (all atria): unavailable (n=0)')

   for group_label, prediction_arrhythmia_flag, group_file_names in prediction_groups:
      # if not len(group_file_names):
      #    print(f'No test files for {group_label}; skipping')
      #    continue
      print(f'Prediction and analysis: {group_label} (n={len(group_file_names)})')
      if testing_data_flag == 1:
         # Focal and flutter checkpoints have different output channels.
         if prediction_arrhythmia_flag == 0:
            parameters['result_folder'] = Path(script_dir) / 'result' / 'focal'
            parameters['model'] = modules.unet_minkowski.MinkowskiUNet(
               in_channels=parameters['n_timepoints'], out_channels=1, D=3
            ).to(parameters['device'])
         else:
            parameters['result_folder'] = Path(script_dir) / 'result' / 'flutter'
            parameters['model'] = modules.unet_minkowski.MinkowskiUNet(
               in_channels=parameters['n_timepoints'], out_channels=3, D=3,
               out_activation='sin_cos_mask'
            ).to(parameters['device'])

      model_path = parameters['result_folder'] / 'best_unet_model.pth'
      parameters['model'].load_state_dict(torch.load(model_path, map_location=parameters['device']))
      if testing_data_flag == 1:
         parameters['result_folder'] = parameters['result_folder'] / group_label
         parameters['result_folder'].mkdir(parents=True, exist_ok=True)

      predicted_data, truth_data = modules.train_predict.predict(
         parameters, group_file_names, testing_data_flag, prediction_arrhythmia_flag, train_predict_flag
      )

      # convert all elements to numpy arrays if they are tensors
      predicted_data = [x.numpy() if hasattr(x, 'numpy') else x for x in predicted_data]
      truth_data = [x.numpy() if hasattr(x, 'numpy') else x for x in truth_data]

      print('prediction done')

      # plot the predicted and true activation time maps
      modules.result_analysis.plot_truth_and_predicted_map(
         truth_data, predicted_data, group_file_names, parameters, testing_data_flag, prediction_arrhythmia_flag
      )

print('done')

#%%
