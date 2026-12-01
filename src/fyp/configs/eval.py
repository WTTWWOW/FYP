"""Evaluation protocol settings. Saved to outputs/<run>/eval/<timestamp>/eval_config.json."""

knn_k = 200 ## number of nearest neighbours to consider in the k-NN classifier
knn_temperature = 0.1 ## temperature for the k-NN classifier
knn_batch_size = 512 ## batch size for the k-NN classifier
linear_probe_epochs = 100 ## number of epochs to train the linear probe
linear_probe_lr = 1e-3 ## learning rate for the linear probe
linear_probe_batch_size = 256 ## batch size for the linear probe
num_workers = 8
feature_batch_size = 512 ## batch size for feature extraction
probed_layer = "backbone_output" ## which layer of the backbone to probe. Only the final backbone output is implemented
