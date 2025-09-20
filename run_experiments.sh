# #!/bin/bash

# # Example experiments with different configurations

# # Uniform Sine experiments with different sequence lengths
# python run_experiment.py \
#     --generator uniform_sine \
#     --sequence_length 5 \
#     --amplitude 1.0 \
#     --hidden_dim 128 \
#     --num_hidden_layers 4

# python run_experiment.py \
#     --generator uniform_sine \
#     --sequence_length 10 \
#     --amplitude 1.0 \
#     --hidden_dim 128 \
#     --num_hidden_layers 4

# # Sine Wave experiments with different frequencies
# python run_experiment.py \
#     --generator sine \
#     --sequence_length 5 \
#     --amplitude 1.0 \
#     --frequency 1.0 \
#     --hidden_dim 128 \
#     --num_hidden_layers 4

# python run_experiment.py \
#     --generator sine \
#     --sequence_length 5 \
#     --amplitude 1.0 \
#     --frequency 2.0 \
#     --hidden_dim 128 \
#     --num_hidden_layers 4

# # Constant Point experiment
# python run_experiment.py \
#     --generator constant \
#     --sequence_length 5 \
#     --hidden_dim 128 \
#     --num_hidden_layers 4

# # Example with different model architecture
# python run_experiment.py \
#     --generator uniform_sine \
#     --sequence_length 5 \
#     --amplitude 1.0 \
#     --hidden_dim 256 \
#     --num_hidden_layers 6 \
#     --num_epochs 400

python run_experiment.py \
    --generator uniform_sine \
    --sequence_length 5 \
    --amplitude 1.0 \
    --hidden_dim 512 \
    --num_hidden_layers 5 \
    --num_epochs 1000
