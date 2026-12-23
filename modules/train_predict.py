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

import torch
import torch.nn as nn
import numpy as np
import time
from . import utility

def print_cuda_memory(label, device, show_peak=False):
    if device.type != 'cuda':
        return

    torch.cuda.synchronize(device)
    allocated_gib = torch.cuda.memory_allocated(device) / 1024**3
    reserved_gib = torch.cuda.memory_reserved(device) / 1024**3
    cuda_device_index = device.index if device.index is not None else torch.cuda.current_device()
    free_bytes, total_bytes = torch.cuda.mem_get_info(cuda_device_index)
    message = (
        f'  GPU memory {label}: '
        f'PyTorch allocated {allocated_gib:.2f} GiB, '
        f'reserved {reserved_gib:.2f} GiB, '
        f'driver free {free_bytes / 1024**3:.2f}/{total_bytes / 1024**3:.2f} GiB'
    )
    if show_peak:
        peak_gib = torch.cuda.max_memory_allocated(device) / 1024**3
        message += f', peak allocated {peak_gib:.2f} GiB'
    print(f'\n{message}')

def mse_loss(predictions, targets):
    # extract features from sparse tensors
    pred_features = predictions.F
    target_features = targets.F
    valid = torch.isfinite(target_features) # NaNs are not valid
    loss = nn.functional.mse_loss(pred_features[valid], target_features[valid])

    return loss


@torch.no_grad()
def _validation_loss(parameters, arrhythmia_flag, cache, rng, passes=1):
    """Average validation MSE over fresh masks, keeping each batch at its usual size."""
    model = parameters['model']
    model.eval()
    names = parameters['file_names_validation']
    prefixes = [name.split('_simulation_results_')[0] for name in names]
    batch_size = parameters['batch_size']
    n_batches = (len(names) + batch_size - 1) // batch_size
    total_loss = 0.0
    for pass_idx in range(passes):
        for batch_idx in range(n_batches):
            step = pass_idx * n_batches + batch_idx + 1
            print(f'\r\033[K  validation batch {step}/{passes * n_batches}',
                  end='\n' if batch_idx + 1 == n_batches else '', flush=True)
            start = batch_idx * batch_size
            end = min(start + batch_size, len(names))
            inputs, targets = utility.load_input_and_target(
                start, end, names, prefixes, parameters, 0, arrhythmia_flag, 0,
                simulation_cache=cache, validation_rng=rng
            )
            total_loss += mse_loss(model(inputs), targets).item()
            del inputs, targets
    return total_loss / (passes * n_batches)


def _select_checkpoint(parameters, arrhythmia_flag, cache, candidates, seed):
    """Replay the same new sequence of electrode masks for each shortlisted epoch."""
    passes = parameters['final_validation_passes']
    print(f"Final validation of {len(candidates)} checkpoints with "
          f"{passes * parameters['n_variants']} masks per simulation (seed {seed})")
    model = parameters['model']
    winner = None
    best_score = float('inf')
    for epoch_loss, epoch, weights in candidates:
        model.load_state_dict(weights)
        score = _validation_loss(parameters, arrhythmia_flag, cache, np.random.RandomState(seed), passes)
        print(f'  Epoch {epoch}: original loss {epoch_loss*1000:.3f}e-3, final loss {score*1000:.3f}e-3')
        if np.isfinite(score) and score < best_score:
            best_score = score
            winner = (epoch, weights)

    if winner is None:
        raise RuntimeError('No checkpoint had a finite final validation loss.')
    epoch, weights = winner
    model.load_state_dict(weights)
    torch.save(weights, parameters['result_folder'] / 'best_unet_model.pth')
    print(f'Selected epoch {epoch} with final validation loss {best_score*1000:.3f}e-3')


def train_model(parameters, arrhythmia_flag, train_predict_flag):
    candidate_count = parameters['checkpoint_candidates']
    if min(candidate_count, parameters['final_validation_passes'], parameters['n_variants']) < 1:
        raise ValueError('Checkpoint count, validation passes and electrode variants must be positive.')
    candidates = []

    # assign the loss function
    criterion = mse_loss

    # Adam optimizer with weight decay
    optimizer = torch.optim.Adam(parameters['model'].parameters(), parameters['learning_rate'], weight_decay=1e-3)
    # weight decay is a regularization technique that adds a penalty to the loss function based on the magnitude of the model's weights. It helps prevent overfitting by discouraging the model from having very large weight values. 
    # weight = weight - learning_rate * gradient - learning_rate * weight_decay * weight

    # reduces learning rate by "factor" if no improvement after "patience" epochs
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.3, patience=3)
    
    # calculate number of batches
    n_train_samples = len(parameters['file_names_train'])
    n_validation_samples = len(parameters['file_names_validation'])
    n_train_batches = (n_train_samples + parameters['batch_size'] - 1) // parameters['batch_size']
    if not n_validation_samples:
        raise ValueError('Checkpoint selection requires validation simulations.')

    # This cache is local to this run and fills as epoch 1 visits each split.
    cache_gib = parameters.get('simulation_cache_gib', 0)
    cache = utility.SimulationCache(cache_gib) if cache_gib > 0 else None

    # Advance this generator across epochs independently of training and the recording cache.
    validation_rng = np.random.RandomState(np.random.randint(2**31))

    # training loop
    best_loss = float('inf')
    epochs_without_improvement = 0
    train_loss_history = []
    val_loss_history = []
    memory_reported = False
    
    # create loss history file with header
    loss_file = open(parameters['result_folder'] / 'loss_history.txt', 'w')
    loss_file.write('train_loss\tval_loss\n')

    for epoch in range(parameters['epochs']):
        print(f'Epoch {epoch+1}')
        epoch_start_time = time.time()

        # shuffle training indices at the start of each epoch
        perm = np.random.permutation(n_train_samples)
        file_names_train = np.array(parameters['file_names_train'])[perm]
        name_prefixes = [file_name.split('_simulation_results_')[0] for file_name in file_names_train] # extract name prefixes for loading clinical data
        
        # training phase
        # ------------------------------
        parameters['model'].train() # set model to training mode
        train_loss = 0.0
        
        # for each batch in training data
        for batch_idx in range(n_train_batches):
            if batch_idx != n_train_batches-1:
                print(f'\r\033[K  training batch {batch_idx+1}/{n_train_batches}', end='', flush=True) 
            elif batch_idx == n_train_batches-1:
                print(f'\r\033[K  training batch {batch_idx+1}/{n_train_batches}', end='\n', flush=True) 
            # \r moves the cursor to the beginning of the line
            # \033[K clears from the cursor to the end of the line
            # end='' stay the same line
            # flush=True makes the progress update appear immediately

            # load batch data
            start_idx = batch_idx * parameters['batch_size']
            end_idx = min((batch_idx + 1) * parameters['batch_size'], n_train_samples)

            device = parameters['device']
            if not memory_reported and device.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(device)

            neural_network_input, neural_network_target = utility.load_input_and_target(
                start_idx, end_idx, file_names_train, name_prefixes, parameters,
                0, arrhythmia_flag, train_predict_flag, simulation_cache=cache
            )

            if not memory_reported:
                print_cuda_memory('after first batch is loaded', device)

            # set gradients to zero
            optimizer.zero_grad() 

            # forward pass: model processes input_data -> predicted activation maps
            outputs = parameters['model'](neural_network_input) # this calls model.forward(input_data)
            # In PyTorch, when you define a model as a subclass of nn.Module, the class implements a special Python method called __call__(). __call__() (defined in nn.Module) -> calls model.forward(). Therefore model(input_data) calls model.forward(input_data).
            
            # calculate loss
            loss = criterion(outputs, neural_network_target)
            
            # backward pass: Compute gradients via backpropagation
            loss.backward()
            
            # update model parameters using Adam optimizer
            optimizer.step()

            if not memory_reported:
                print_cuda_memory('after first training step', device, show_peak=True)
                memory_reported = True
            
            # accumulate training loss
            train_loss += loss.item()
            del loss, outputs, neural_network_input, neural_network_target
              
        # average training loss over all batches
        train_loss /= n_train_batches
        train_loss_history.append(train_loss)

        val_loss = _validation_loss(parameters, arrhythmia_flag, cache, validation_rng)
        if parameters['device'].type == 'cuda':
            torch.cuda.empty_cache()

        if epoch == 0 and cache is not None:
            print(f'  RAM cache holds {len(cache.samples)}/{n_train_samples + n_validation_samples} '
                  f'simulations ({cache.used_bytes / 1024**3:.2f} GiB of {cache_gib} GiB)')

        val_loss_history.append(val_loss)

        # write current epoch losses to file
        loss_file.write(f'{train_loss}\t{val_loss}\n')
        loss_file.flush() # force to write the data to the file immediately. because by default, file I/O is buffered and may be written after the file is closed.

        # scheduler will automatically adjust learning rate if no improvement
        scheduler.step(val_loss)

        # Snapshot weights and buffers on the CPU so later optimizer steps cannot change them.
        if np.isfinite(val_loss) and (len(candidates) < candidate_count or val_loss < candidates[-1][0]):
            weights = parameters['model'].state_dict()
            for key, tensor in weights.items():
                weights[key] = tensor.to(device='cpu', copy=True)
            candidates.append((val_loss, epoch + 1, weights))
            candidates.sort(key=lambda candidate: candidate[0])
            del candidates[candidate_count:]
        
        # early stopping
        if val_loss < best_loss:
            if val_loss < best_loss - 0.05e-3:
                epochs_without_improvement = 0

            best_loss = val_loss
            # Keep a usable provisional checkpoint if training is interrupted.
            torch.save(candidates[0][2], parameters['result_folder'] / 'best_unet_model.pth')
        elif val_loss >= best_loss:
            epochs_without_improvement += 1
            print(f'  no improvement for {epochs_without_improvement} epoch(s). min val loss: {best_loss*1000:.3f}e-3')
            
            if epochs_without_improvement >= parameters['early_stopping_patience']:
                print(f"  early stopping triggered after {epoch+1} epochs")
                print(f"  best validation loss: {best_loss*1000:.3f}e-3")
                break
    
        epoch_end_time = time.time()
        epoch_duration = (epoch_end_time - epoch_start_time) / 60
        print(f"  training/validation Loss: {train_loss*1000:.3f}e-3 / {val_loss*1000:.3f}e-3")
        print(f"  computation time: {epoch_duration:.2f} minutes")

    loss_file.close()
    if not candidates:
        raise RuntimeError('No epoch had a finite validation loss.')
    final_seed = validation_rng.randint(2**31)
    _select_checkpoint(parameters, arrhythmia_flag, cache, candidates, final_seed)


def predict(parameters, file_names_test, testing_data_flag, arrhythmia_flag, train_predict_flag):
    if arrhythmia_flag == 0:
        n_out_channel = 1
    elif arrhythmia_flag == 1:
        n_out_channel = 3

    parameters['model'].eval()

    n_test_samples = len(file_names_test)
    n_test_batches = (n_test_samples + parameters['batch_size'] - 1) // parameters['batch_size']

    electrode_masks = []
    predictions = [] # (n_out_channel, n_nodes of n_batch of atria)
    truths = [] # (n_out_channel, n_nodes of n_batch of atria)
    with torch.no_grad():
        for batch_idx in range(n_test_batches):
            if batch_idx != n_test_batches-1:
                print(f'\r\033[K  prediction batch {batch_idx+1}/{n_test_batches}', end='', flush=True)
            elif batch_idx == n_test_batches-1:
                print(f'\r\033[K  prediction batch {batch_idx+1}/{n_test_batches}', end='\n', flush=True)

            start_idx = batch_idx * parameters['batch_size']
            end_idx = min((batch_idx + 1) * parameters['batch_size'], n_test_samples)

            # load data
            if testing_data_flag == 0: # simulation data
                name_prefixes = [file_name.split('_simulation_results_')[0] for file_name in file_names_test] # extract name prefixes
            elif testing_data_flag == 1: # clinical data
                name_prefixes = [file_name[:-len('_clinical_data.npz')] for file_name in file_names_test] # extract name prefixes

            neural_network_input, neural_network_target = utility.load_input_and_target(
                start_idx, end_idx, file_names_test, name_prefixes, parameters,
                testing_data_flag, arrhythmia_flag, train_predict_flag,
                electrode_masks=electrode_masks, save_input_egms=True,
            )

            # forward pass
            outputs = parameters['model'](neural_network_input)

            # get coordinates from the sparse tensor output: shape (batch * n_nodes, 4) — [batch_idx, x, y, z]
            coords = outputs.C.cpu()
            target_coords = neural_network_target.C.cpu()

            # compute min coordinate for dense conversion (required if any coordinate is negative)
            min_coord = coords[:, 1:].min(dim=0).values # shape: (3,)

            # extract predictions per sample (n_nodes may differ per sample)
            dense = outputs.dense(min_coordinate=min_coord)
            prediction_dense = dense[0].cpu() # shape: (batch, n_out_channel, X, Y, Z)

            current_batch_size = end_idx - start_idx
            for b in range(current_batch_size):
                # get spatial coords for this sample
                id = coords[:, 0] == b
                sample_coords = (coords[id, 1:] - min_coord).numpy()  # (n_nodes_b, 3)
                n_nodes_b = sample_coords.shape[0]

                # extract predictions at each node coordinate
                pred_b = np.zeros((n_out_channel, n_nodes_b), dtype=np.float32)
                for n, (x, y, z) in enumerate(sample_coords):
                    pred_b[:, n] = prediction_dense[b, :, x, y, z]
                predictions.append(pred_b) # shape: (n_out_channel, n_nodes_b)

                # extract truth features for this sample
                id = target_coords[:, 0] == b
                truth_b = neural_network_target.F.cpu()[id, :].T  # shape: (n_out_channel, n_nodes_b)
                truths.append(truth_b)

    return predictions, truths, electrode_masks
