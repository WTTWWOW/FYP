""" Training settings, saved to each run's config.json."""
# Method
model = "SimCLR"
backbone = "resnet18"

# Data
trained_on_dataset = "CIFAR-10" # Dataset registry see utils_src._DATASETS
input_size = 224
num_workers = 8

# Training
batch_size = 256
seed = 42
max_epochs = 20
lr = 1e-3 

# Augmentation
vf_prob = 0.5 # For SimCLR, this is the probability of applying the vertical flip augmentation
rr_prob = 0.5 # For SimCLR, this is the probability of applying the random rotation augmentation

