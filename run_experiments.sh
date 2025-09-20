# Compare AR vs Bidirectional Transformer on uniform sine data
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

# Compare on constant point data
python run_experiment.py \
    --model_type ar_transformer \
    --generator constant \
    --sequence_length 5 \
    --amplitude 1.0 \
    --hidden_dim 128 \
    --time_embed_dim 16 \
    --num_hidden_layers 3 \
    --num_heads 4 \
    --num_epochs 1000

python run_experiment.py \
    --model_type bidirectional_transformer \
    --generator constant \
    --sequence_length 5 \
    --amplitude 1.0 \
    --hidden_dim 128 \
    --time_embed_dim 16 \
    --num_hidden_layers 3 \
    --num_heads 4 \
    --num_epochs 1000