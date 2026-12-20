tmux  
==============================  
It manages multiple terminal sessions and keeps them running after SSH disconnects.  
To start it: 
```bash
tmux 
```
To view it: 
```bash
tmux attach -t 0  
```

To run the U-Net  
==============================  
NOTE: The computer may slow down over time, so it’s a good idea to reboot it before starting each new training session. I’ve noticed that after running several training sessions, the training became four times slower. However, after a reboot, the training speed returns to normal.

Run Docker
```bash
docker run --gpus all -it \
-v /home/j/Desktop/ssd/git:/workspace \
-v /home/j/Desktop/hdd/share_folder:/home/j/Desktop/hdd/share_folder \
-v /home/j/Desktop/ssd/carto3_data/processed:/home/j/Desktop/ssd/carto3_data/processed \
-v /home/j/Desktop/ssd/git/ArrhythmiaNet/result/processed_clinical_data:/home/j/Desktop/ssd/git/ArrhythmiaNet/result/processed_clinical_data \
-v /home/j/Documents/box/carto3_files/data_npz/good:/home/j/Documents/box/carto3_files/data_npz/good \
-v /home/j/Documents/box/codes/common:/home/j/Documents/box/codes/common \
-p 8888:8888 \
my_minkowski_image:latest /bin/bash
```
Run codes
```bash
python3 ArrhythmiaNet/main_u_net.py
```

### Training data in RAM

`parameters['simulation_cache_gib']` in `main_u_net.py` limits the CPU memory used for cached arrays. The default is 64 GiB. The current flutter training and validation splits use about 54 GiB. Allow extra memory for batches and the rest of the system. Set the limit to `0` to disable caching.

The first epoch caches the windowed electrograms, targets and coordinates as each simulation is read. At the end of that epoch, the log reports the number of cached simulations and their size. Samples that exceed the limit are read from disk as needed. The cache is released when training ends.

Training draws three new electrode masks per simulation on every pass and applies them on the model device. Validation uses the full recording. Prediction bypasses the cache.

To exit docker, command line
```bash
exit
```

Personal note:
To save the Tmux Terminal text,
exit Docker
tmux capture-pane -p -S - > ./terminal_note.txt

Install Minkowski Engine Docker  
==============================  
Install standard Docker Engine in Ubuntu  
```bash
sudo apt update  
sudo apt install -y docker.io  
sudo systemctl enable docker --now  
sudo usermod -aG docker $USER  
```
Restart Ubuntu  

Install NVIDIA Container Toolkit  
```bash
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | sudo tee /etc/apt/sources.list.d/nvidia-docker.list
sudo apt update
sudo apt install -y nvidia-docker2
sudo systemctl restart docker
```

Install Minkowski Engine  
```bash
docker pull chrischoy/minkowski_engine:latest
```

Run the Docker container (and install Python libraries as needed)  
```bash
docker run --gpus all -it \
-v /home/j/Desktop/ssd/git:/workspace \
-v /home/j/Desktop/hdd/share_folder:/home/j/Desktop/hdd/share_folder \
-v /home/j/Documents/box/carto3_files/data_npz:/home/j/Documents/box/carto3_files/data_npz \
-p 8888:8888 \
chrischoy/minkowski_engine:latest /bin/bash
```
```bash
apt update
pip install matplotlib
pip install plotly
pip install kaleido
pip install pandas
```
Plotly's PNG export also needs Chrome or Chromium. If neither is installed, run `plotly_get_chrome`.

Save the installed libraries in the Docker container.  
NOTE: Run this outside the container (in another terminal).  
```bash
docker commit de73b12de16d my_minkowski_image
```
"de73b12de16d" is from the terminal "root@de73b12de16d:/workspace#" and it's different each time.  

Misc notes  
==============================  
The minkowski engine docker container is Ubuntu 18.  

3D data dimensions (t, depth, height, width).  

If docker is running, open a new Terminal, command line to kill all docker containers:  
```bash
docker stop $(docker ps -q)  
```
