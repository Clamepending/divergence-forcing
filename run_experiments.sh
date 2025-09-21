# Compare AR vs Bidirectional Transformer with different sampling methods

# Autoregressive Transformer with AR sampling (default)
python run_experiment.py \
    --model_type ar_transformer \
    --generator uniform_sine \
    --sequence_length 5 \
    --amplitude 1.0 \
    --hidden_dim 128 \
    --time_embed_dim 16 \
    --num_hidden_layers 3 \
    --num_heads 4 \
    --num_epochs 1000

# Autoregressive Transformer with bidirectional sampling
python run_experiment.py \
    --model_type ar_transformer \
    --generator uniform_sine \
    --sequence_length 5 \
    --amplitude 1.0 \
    --hidden_dim 128 \
    --time_embed_dim 16 \
    --num_hidden_layers 3 \
    --num_heads 4 \
    --num_epochs 1000 \
    --sample_bidirectionally

# Bidirectional Transformer with AR sampling
python run_experiment.py \
    --model_type bidirectional_transformer \
    --generator uniform_sine \
    --sequence_length 5 \
    --amplitude 1.0 \
    --hidden_dim 128 \
    --time_embed_dim 16 \
    --num_hidden_layers 3 \
    --num_heads 4 \
    --num_epochs 1000

# Bidirectional Transformer with bidirectional sampling
python run_experiment.py \
    --model_type bidirectional_transformer \
    --generator uniform_sine \
    --sequence_length 5 \
    --amplitude 1.0 \
    --hidden_dim 128 \
    --time_embed_dim 16 \
    --num_hidden_layers 3 \
    --num_heads 4 \
    --num_epochs 1000 \
    --sample_bidirectionally