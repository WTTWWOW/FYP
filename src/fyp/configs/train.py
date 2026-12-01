"""Training settings. Every name here is saved to outputs/<run>/config.json."""

model = "SimCLR"
backbone = "resnet18"
trained_on_dataset = "CIFAR-10"
num_workers = 8
batch_size = 256
seed = 42
max_epochs = 20
input_size = 224
num_ftrs = 32
vf_prob = 0.5 ## for SimCLR, this is the probability of applying the vertical flip augmentation
rr_prob = 0.5 ## for SimCLR, this is the probability of applying the random rotation augmentation
lr = 1e-3 ## learning rate
