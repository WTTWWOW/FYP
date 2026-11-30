model = "SimCLR"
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
knn_k = 200 ## number of nearest neighbours to consider in the k-NN classifier
knn_temperature = 0.1 ## temperature for the k-NN classifier
knn_batch_size = 500 ## batch size for the k-NN classifier
linear_probe_epochs = 100 ## number of epochs to train the linear probe
linear_probe_lr = 1e-3 ## learning rate for the linear probe
linear_probe_batch_size = 256 ## batch size for the linear probe

