
for epoch in range(2):
    print(f'Epoch {epoch+1}')

    for batch_idx in range(70):
        if batch_idx != 70-1:
            print(f'\r\033[K  Training batch {batch_idx+1}/{70}', end='', flush=True) 
        elif batch_idx == 70-1:
            print(f'\r\033[K  Training batch {batch_idx+1}/{70}', end='\n', flush=True) 
        # \r moves the cursor to the beginning of the line
        # \033[K clears from the cursor to the end of the line
        # end='' stay the same line
        # flush=True makes the progress update appear immediately

    for batch_idx in range(20):
        if batch_idx != 20-1:
            print(f'\r\033[K  Validation batch {batch_idx+1}/{20}', end='', flush=True)
        elif batch_idx == 20-1:
            print(f'\r\033[K  Validation batch {batch_idx+1}/{20}', end='\n', flush=True)

    print(f'  no improvement for {1} epoch(s). min val loss: {0.001*1000:.3f}e-3')
    
    print(f"  early stopping triggered after {7} epochs")
    print(f"  best validation loss: {0.001*1000:.3f}e-3")

for batch_idx in range(10):
    if batch_idx != 10-1:
        print(f'\r\033[K  Prediction batch {batch_idx+1}/{10}', end='', flush=True)
    elif batch_idx == 10-1:
        print(f'\r\033[K  Prediction batch {batch_idx+1}/{10}', end='\n', flush=True)
