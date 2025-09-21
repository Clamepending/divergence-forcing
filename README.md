# Divergence Forcing — Flow Matching on 2D Trajectory Sequences

This repository explores simple sequence generative modeling with flow matching. A neural network learns a time‑dependent velocity field that transports Gaussian noise (t=0) to data (t=1). The project includes:

- Simple 2D synthetic sequence generators (constant, sine, uniform sine)
- Three model families: bidirectional MLP, autoregressive transformer, bidirectional transformer
- A lightweight training loop using the flow‑matching objective
- Euler integration for sampling trajectories and rich visualizations (PNG + GIF)

## Contents

- `dataset.py`: Sequence generators and PyTorch `Dataset`
- `model.py`: Bidirectional MLP velocity field
- `ar_transformer.py`: Autoregressive transformer (causal attention)
- `bidirectional_transformer.py`: Bidirectional transformer (full attention)
- `train.py`: Training loop (flow matching loss)
- `sample.py`: Standalone sampler + visuals for saved MLP checkpoint
- `run_experiment.py`: End‑to‑end experiment script (train + sample + save outputs)
- `run_experiments.sh`: Example experiment commands
- `utils.py`: Plotting utilities (loss curves, trajectory snapshots, GIF animations)
- `visualize_dataset.py`: Dataset visualizer
- `models/`: Saved checkpoints
- `visuals/`: Saved plots and animations

## Setup

Requirements (see `requirements.txt`):

- torch>=2.0.0
- numpy>=1.21.0
- matplotlib>=3.4.0
- tqdm>=4.65.0

Install:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

GPU is used automatically if CUDA is available; otherwise CPU is used.

## Data: 2D Sequence Generators

All sequences are length `L` (default 5) of 2D points `(x, y)`.

- Constant (`ConstantPointGenerator`): repeats a fixed point 5 times
- Sine (`SineWaveGenerator`): x is linspace in [0,1], y = A sin(2π f t + φ)
- Uniform Sine (`UniformSineGenerator`):
  - Sample x₀ ~ Uniform[-2,1], φ ~ Uniform[-π, π]
  - xᵢ = x₀ + i/(L-1), yᵢ = A sin(π xᵢ + φ)

Preview datasets:

```bash
python visualize_dataset.py
```

Saves a grid to `visuals/dataset_visualization.png`.

## Models

- Bidirectional MLP (`model.BidirectionalMLP`):
  - Flattens the whole sequence; time embedding is added inside the MLP
- AR Transformer (`ar_transformer.AR_Transformer`):
  - Causal self‑attention over the sequence; time‑adaptive layer norms
- Bidirectional Transformer (`bidirectional_transformer.BidirectionalTransformer`):
  - Full self‑attention over the sequence; time‑adaptive layer norms

All models output velocities with shape `[batch, sequence_length, 2]`.

## Objective: Flow Matching (Velocity MSE)

Training samples a time `t ~ Uniform[0,1]`, linearly interpolates between noise and data `x_t = noise + (x - noise) * t`, and minimizes:

\[ \mathcal{L} = \mathbb{E}[\| v_\theta(x_t, t) - (x - noise) \|^2] \]

See `train.train` for the minimal implementation.

## End‑to‑End Experiments

The unified entry‑point is `run_experiment.py` which trains, saves a checkpoint, samples trajectories, and writes visuals.

Example: Bidirectional transformer on uniform sine data

```bash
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
```

Example: Autoregressive transformer on constant data

```bash
python run_experiment.py \
  --model_type ar_transformer \
  --generator constant \
  --sequence_length 5 \
  --hidden_dim 128 \
  --time_embed_dim 16 \
  --num_hidden_layers 3 \
  --num_heads 4 \
  --num_epochs 1000
```

You can find more ready‑to‑run commands in `run_experiments.sh`.

### CLI Reference (run_experiment.py)

- `--generator`: one of `constant`, `sine`, `uniform_sine` (required)
- `--sequence_length`: int, default 5
- `--amplitude`: float, default 1.0 (used by sine/uniform_sine)
- `--frequency`: float, default 1.0 (used by sine)
- `--model_type`: `mlp`, `ar_transformer`, or `bidirectional_transformer` (default `mlp`)
- `--hidden_dim`: int, default 512
- `--num_hidden_layers`: int, default 5
- `--time_embed_dim`: int, default 16 (transformers)
- `--num_heads`: int, default 2 (transformers)
- `--batch_size`: int, default 512
- `--num_epochs`: int, default 300
- `--learning_rate`: float, default 1e-3
- `--dataset_size`: int, default 1000
- `--num_samples`: int, default 3 (for sampling after training)
- `--num_steps`: int, default 100 (Euler steps for sampling)

### Outputs

After a run, artifacts are saved using an experiment name prefix like:

- MLP: `{generator}_mlp_seq{L}_h{H}_l{Layers}`
- AR Transformer: `{generator}_autoregressive_seq{L}_h{H}_l{Layers}_heads{Heads}`
- Bidirectional Transformer: `{generator}_bidirectional_seq{L}_h{H}_l{Layers}_heads{Heads}`

Files written:

- `models/{exp}.pt`: checkpoint with model, optimizer, losses, and args
- `visuals/{exp}_loss.png`: training loss curve
- `visuals/{exp}_trajectories.png`: sampled trajectory snapshots (start/mid/end)
- `visuals/{exp}_animation.gif`: animated evolution over time

## Sampling Only

- From a saved MLP checkpoint (default path used in `sample.py`):

```bash
python sample.py
```

This loads `models/bidirectional_mlp_model.pt`, samples, and saves:

- `visuals/constant_seq5_h512_l5_trajectories.png`
- `visuals/constant_seq5_h512_l5_animation.gif`

- From any model within a script/notebook, you can also call `model.sample(noise, num_steps)` or re‑use `sample.sample_trajectories`.

## File Tree (key files)

```
/…/divergence-forcing/
├─ dataset.py
├─ model.py
├─ ar_transformer.py
├─ bidirectional_transformer.py
├─ train.py
├─ sample.py
├─ run_experiment.py
├─ run_experiments.sh
├─ utils.py
├─ visualize_dataset.py
├─ models/
└─ visuals/
```

## Tips & Notes

- Reproducibility: The current scripts do not set random seeds; expect run‑to‑run variation.
- Stability: Increase `--batch_size` or reduce `--learning_rate` if training oscillates.
- Speed: Use smaller `--hidden_dim`, fewer `--num_hidden_layers`, or fewer `--num_steps` to iterate faster.
- CPU runs are fine for these toy problems; GPU is preferred for large sweeps.

## License

No license file is present in this repository.

## Citation

If you use or build upon this code, please cite this repository:

```
@software{divergence_forcing_2025,
  title  = {Divergence Forcing — Flow Matching on 2D Trajectory Sequences},
  author = {Crate, Jameson},
  year   = {2025},
  url    = {https://github.com/…}
}
```
