"""Evaluation settings, saved to each run's eval_config.json.
"""

# k-NN settings
knn_k = 200 
knn_temperature = 0.1 # Close neighbours weigh more at low temp
knn_batch_size = 512 

# Linear probe settings
linear_probe_epochs = 100 
linear_probe_lr = 1e-3 
linear_probe_batch_size = 256 
num_workers = 8
feature_batch_size = 512 # batch size for feature extraction
probed_layer = "backbone_output" # Only the final backbone output is implemented for now