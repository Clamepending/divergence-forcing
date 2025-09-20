# Example with MLP
python run_experiment.py \
    --model_type mlp \
    --generator constant \
    --sequence_length 5 \
    --amplitude 1.0 \
    --hidden_dim 512 \
    --num_hidden_layers 5 \
    --num_epochs 1000

# Example with Transformer
python run_experiment.py \
    --model_type transformer \
    --generator uniform_sine \
    --sequence_length 5 \
    --amplitude 1.0 \
    --hidden_dim 8 \
    --time_embed_dim 16 \
    --num_hidden_layers 3 \
    --num_heads 2 \
    --num_epochs 1000