# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# GLIDE: https://github.com/openai/glide-text2im
# MAE: https://github.com/facebookresearch/mae/blob/main/models_mae.py
# --------------------------------------------------------

import torch
import torch.nn as nn
import numpy as np
import math
from timm.models.vision_transformer import PatchEmbed, Attention, Mlp


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


#################################################################################
#               Embedding Layers for Timesteps and Class Labels                 #
#################################################################################

class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        :param t: a 1-D Tensor of N indices, one per batch element.
                          These may be fractional.
        :param dim: the dimension of the output.
        :param max_period: controls the minimum frequency of the embeddings.
        :return: an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


class LabelEmbedder(nn.Module):
    """
    Embeds class labels into vector representations. Also handles label dropout for classifier-free guidance.
    """
    def __init__(self, num_classes, hidden_size, dropout_prob):
        super().__init__()
        use_cfg_embedding = dropout_prob > 0
        self.embedding_table = nn.Embedding(num_classes + use_cfg_embedding, hidden_size)
        self.num_classes = num_classes
        self.dropout_prob = dropout_prob

    def token_drop(self, labels, force_drop_ids=None):
        """
        Drops labels to enable classifier-free guidance.
        """
        if force_drop_ids is None:
            drop_ids = torch.rand(labels.shape[0], device=labels.device) < self.dropout_prob
        else:
            drop_ids = force_drop_ids == 1
        labels = torch.where(drop_ids, self.num_classes, labels)
        return labels

    def forward(self, labels, train, force_drop_ids=None):
        use_dropout = self.dropout_prob > 0
        if (train and use_dropout) or (force_drop_ids is not None):
            labels = self.token_drop(labels, force_drop_ids)
        embeddings = self.embedding_table(labels)
        return embeddings


#################################################################################
#                                 Core DiT Model                                #
#################################################################################

class DiTBlock(nn.Module):
    """
    A DiT block with adaptive layer norm zero (adaLN-Zero) conditioning.
    """
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, **block_kwargs):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(hidden_size, num_heads=num_heads, qkv_bias=True, **block_kwargs)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.mlp = Mlp(in_features=hidden_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
        x = x + gate_msa.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class FinalLayer(nn.Module):
    """
    The final layer of DiT.
    """
    def __init__(self, hidden_size, patch_size, out_channels):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x


class DiT(nn.Module):
    """
    Diffusion model with a Transformer backbone.
    """
    def __init__(
        self,
        input_size=32,
        patch_size=2,
        in_channels=4,
        hidden_size=1152,
        depth=28,
        num_heads=16,
        mlp_ratio=4.0,
        class_dropout_prob=0.1,
        num_classes=1000,
        learn_sigma=True,
    ):
        super().__init__()
        self.learn_sigma = learn_sigma
        self.in_channels = in_channels
        self.out_channels = in_channels * 2 if learn_sigma else in_channels
        self.patch_size = patch_size
        self.num_heads = num_heads

        self.x_embedder = PatchEmbed(input_size, patch_size, in_channels, hidden_size, bias=True)
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.y_embedder = LabelEmbedder(num_classes, hidden_size, class_dropout_prob)
        num_patches = self.x_embedder.num_patches
        # Will use fixed sin-cos embedding:
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, hidden_size), requires_grad=False)

        self.blocks = nn.ModuleList([
            DiTBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio) for _ in range(depth)
        ])
        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels)
        self.initialize_weights()

    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # Initialize (and freeze) pos_embed by sin-cos embedding:
        pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], int(self.x_embedder.num_patches ** 0.5))
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        # Initialize patch_embed like nn.Linear (instead of nn.Conv2d):
        w = self.x_embedder.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.x_embedder.proj.bias, 0)

        # Initialize label embedding table:
        nn.init.normal_(self.y_embedder.embedding_table.weight, std=0.02)

        # Initialize timestep embedding MLP:
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        # Zero-out adaLN modulation layers in DiT blocks:
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Zero-out output layers:
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def unpatchify(self, x):
        """
        x: (N, T, patch_size**2 * C)
        imgs: (N, H, W, C)
        """
        c = self.out_channels
        p = self.x_embedder.patch_size[0]
        h = w = int(x.shape[1] ** 0.5)
        assert h * w == x.shape[1]

        x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
        x = torch.einsum('nhwpqc->nchpwq', x)
        imgs = x.reshape(shape=(x.shape[0], c, h * p, h * p))
        return imgs

    def forward(self, x, t, y):
        """
        Forward pass of DiT.
        x: (N, C, H, W) tensor of spatial inputs (images or latent representations of images)
        t: (N,) tensor of diffusion timesteps
        y: (N,) tensor of class labels
        """
        x = self.x_embedder(x) + self.pos_embed  # (N, T, D), where T = H * W / patch_size ** 2
        t = self.t_embedder(t)                   # (N, D)
        y = self.y_embedder(y, self.training)    # (N, D)
        c = t + y                                # (N, D)
        for block in self.blocks:
            x = block(x, c)                      # (N, T, D)
        x = self.final_layer(x, c)                # (N, T, patch_size ** 2 * out_channels)
        x = self.unpatchify(x)                   # (N, out_channels, H, W)
        return x

    def forward_with_cfg(self, x, t, y, cfg_scale):
        """
        Forward pass of DiT, but also batches the unconditional forward pass for classifier-free guidance.
        """
        # https://github.com/openai/glide-text2im/blob/main/notebooks/text2im.ipynb
        half = x[: len(x) // 2]
        combined = torch.cat([half, half], dim=0)
        model_out = self.forward(combined, t, y)
        # For exact reproducibility reasons, we apply classifier-free guidance on only
        # three channels by default. The standard approach to cfg applies it to all channels.
        # This can be done by uncommenting the following line and commenting-out the line following that.
        # eps, rest = model_out[:, :self.in_channels], model_out[:, self.in_channels:]
        eps, rest = model_out[:, :3], model_out[:, 3:]
        cond_eps, uncond_eps = torch.split(eps, len(eps) // 2, dim=0)
        half_eps = uncond_eps + cfg_scale * (cond_eps - uncond_eps)
        eps = torch.cat([half_eps, half_eps], dim=0)
        return torch.cat([eps, rest], dim=1)


#################################################################################
#                   Sine/Cosine Positional Embedding Functions                  #
#################################################################################
# https://github.com/facebookresearch/mae/blob/main/util/pos_embed.py

def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False, extra_tokens=0):
    """
    grid_size: int of the grid height and width
    return:
    pos_embed: [grid_size*grid_size, embed_dim] or [1+grid_size*grid_size, embed_dim] (w/ or w/o cls_token)
    """
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)  # here w goes first
    grid = np.stack(grid, axis=0)

    grid = grid.reshape([2, 1, grid_size, grid_size])
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid)
    if cls_token and extra_tokens > 0:
        pos_embed = np.concatenate([np.zeros([extra_tokens, embed_dim]), pos_embed], axis=0)
    return pos_embed


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    assert embed_dim % 2 == 0

    # use half of dimensions to encode grid_h
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2)
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2)

    emb = np.concatenate([emb_h, emb_w], axis=1) # (H*W, D)
    return emb


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """
    embed_dim: output dimension for each position
    pos: a list of positions to be encoded: size (M,)
    out: (M, D)
    """
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.
    omega = 1. / 10000**omega  # (D/2,)

    pos = pos.reshape(-1)  # (M,)
    out = np.einsum('m,d->md', pos, omega)  # (M, D/2), outer product

    emb_sin = np.sin(out) # (M, D/2)
    emb_cos = np.cos(out) # (M, D/2)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
    return emb


#################################################################################
#                          Video DiT Helper Functions                           #
#################################################################################

def framewise_patch_embed(patch_embed, x):
    """
    Apply 2D patch embedding independently to each frame in a video.
    
    Args:
        patch_embed: PatchEmbed module from timm (expects 2D images)
        x: (N, C, T, H, W) video tensor
        
    Returns:
        tokens: (N, T*P, D) where P = H*W/patch_size^2 is patches per frame
        T: number of frames (returned for later use in unpatchify)
        
    Implementation:
        1. Rearrange to (N, T, C, H, W) - put time dimension first
        2. Merge batch and time: (N*T, C, H, W) - treat each frame as a separate image
        3. Apply 2D patch embedding: (N*T, P, D)
        4. Reshape back to (N, T, P, D) then flatten to (N, T*P, D)
        
    This allows us to reuse the existing 2D PatchEmbed without modification.
    """
    N, C, T, H, W = x.shape
    x = x.permute(0, 2, 1, 3, 4)        # (N, T, C, H, W)
    x = x.reshape(N*T, C, H, W)         # merge time into batch
    tokens = patch_embed(x)             # (N*T, P, D) where P = H*W/patch_size^2
    tokens = tokens.view(N, T, -1, tokens.shape[-1])  # (N, T, P, D)
    tokens = tokens.reshape(N, T * tokens.shape[2], tokens.shape[3])  # (N, T*P, D)
    return tokens, T


def get_1d_sincos_time_embed(embed_dim, T):
    """
    Create 1D sinusoidal temporal positional embeddings for video frames.
    
    Args:
        embed_dim: embedding dimension (must be even)
        T: number of time steps (frames)
        
    Returns:
        emb: (T, embed_dim) numpy array of temporal positional embeddings
        
    This is analogous to get_1d_sincos_pos_embed_from_grid but specifically
    for temporal dimension. Each frame gets a unique temporal embedding based
    on its frame index (0, 1, 2, ..., T-1).
    """
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega = 1.0 / (10000 ** (omega / (embed_dim // 2)))
    t = np.arange(T, dtype=np.float64)[:, None]  # (T, 1)
    out = t @ omega[None, :]                     # (T, D/2)
    emb = np.concatenate([np.sin(out), np.cos(out)], axis=1)  # (T, D)
    return emb


def add_spatiotemporal_pos(x, spatial_pe, T):
    """
    Add combined spatial and temporal positional encodings to video tokens.
    
    Args:
        x: (N, T*P, D) - tokenized video (T frames, P patches per frame)
        spatial_pe: (1, P, D) - 2D spatial positional encoding for one frame
        T: number of frames
        
    Returns:
        x with added positional encodings: (N, T*P, D)
        
    Implementation:
        1. Spatial PE: Repeat the per-frame spatial encoding for all T frames
           - Original: (1, P, D) describes position within one frame
           - Extended: (1, T*P, D) - same spatial pattern repeated T times
           
        2. Temporal PE: Create frame-index encoding and repeat for all patches
           - Create: (T, D) - one encoding per frame
           - Repeat each for P patches: (1, T*P, D)
           - Pattern: [frame0]*P, [frame1]*P, ..., [frameT-1]*P
           
        3. Sum all three: tokens + spatial + temporal
           - Each token knows: its position within frame (spatial) + which frame (temporal)
    """
    N, L, D = x.shape
    P = spatial_pe.shape[1]
    assert L % P == 0 and (L // P) == T, f"Token length {L} must be T*P where T={T} and P={P}"

    # Spatial PE: repeat per-frame spatial encoding for all frames
    spatial = spatial_pe.repeat(1, T, 1)  # (1, T*P, D)

    # Temporal PE: create frame embeddings and repeat for all patches in each frame
    time_pe = torch.from_numpy(get_1d_sincos_time_embed(D, T)).float().to(x.device)  # (T, D)
    time_pe = time_pe[:, None, :].repeat(1, P, 1).reshape(1, T*P, D)  # (1, T*P, D)

    return x + spatial + time_pe


def unpatchify_video(x, T, patch_size, out_channels):
    """
    Convert sequence of patch tokens back to video format.
    
    Args:
        x: (N, T*P, patch_size^2 * out_channels) - output from final layer
        T: number of frames
        patch_size: size of each patch
        out_channels: number of output channels
        
    Returns:
        video: (N, out_channels, T, H, W)
        
    Implementation (reverse of patchify):
        1. Reshape to (N, T, h, w, patch_size, patch_size, out_channels)
           where h*w = P (number of patches per frame)
        2. Permute to (N, out_channels, T, h, patch_size, w, patch_size)
        3. Reshape to (N, out_channels, T, H, W) where H = h*patch_size
        
    This is the video version of DiT's unpatchify method.
    """
    N, L, D = x.shape
    p = patch_size
    c = out_channels
    P = L // T  # patches per frame
    h = w = int(P ** 0.5)
    assert h * w == P, f"Patches per frame {P} must be a perfect square"

    x = x.view(N, T, h, w, p, p, c)            # (N, T, h, w, p, p, C)
    x = x.permute(0, 6, 1, 2, 4, 3, 5)         # (N, C, T, h, p, w, p)
    x = x.reshape(N, c, T, h*p, w*p)           # (N, C, T, H, W)
    return x


#################################################################################
#                              Video DiT Model                                  #
#################################################################################

class VideoDiT(DiT):
    """
    Video Diffusion Transformer - extends DiT to handle video inputs.
    
    Key differences from DiT:
        - Input: (N, C, T, H, W) instead of (N, C, H, W)
        - Output: (N, out_channels, T, H, W) instead of (N, out_channels, H, W)
        - Positional encoding: spatial + temporal instead of just spatial
        - Patch embedding: applied frame-wise
        - Transformer blocks: unchanged (attention now over T*P tokens)
        
    The model processes videos by:
        1. Treating each frame independently for patch embedding
        2. Creating a long sequence of T*P tokens (T frames × P patches/frame)
        3. Adding both spatial (within-frame) and temporal (across-frame) position info
        4. Running standard transformer blocks (attention mixes space and time)
        5. Unpatchifying back to video format
    """
    
    def __init__(
        self,
        input_size=32,
        patch_size=2,
        in_channels=4,
        hidden_size=1152,
        depth=28,
        num_heads=16,
        mlp_ratio=4.0,
        class_dropout_prob=0.1,
        num_classes=1000,
        learn_sigma=True,
    ):
        # Initialize parent DiT class - this sets up all the transformer blocks,
        # embedders, and most of the architecture
        super().__init__(
            input_size=input_size,
            patch_size=patch_size,
            in_channels=in_channels,
            hidden_size=hidden_size,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            class_dropout_prob=class_dropout_prob,
            num_classes=num_classes,
            learn_sigma=learn_sigma,
        )
        
        # Rename pos_embed to spatial_pos_embed for clarity
        # This is the 2D spatial positional encoding for patches within a single frame
        # Shape: (1, P, hidden_size) where P = (input_size/patch_size)^2
        self.spatial_pos_embed = self.pos_embed
        delattr(self, 'pos_embed')  # Remove the old name to avoid confusion
        
        # Note: spatial_pos_embed is already initialized by parent's initialize_weights()
        # It contains the 2D sinusoidal position embeddings for a single frame
        
    def unpatchify(self, x, T):
        """
        Override parent's unpatchify to handle video format.
        
        Args:
            x: (N, T*P, patch_size^2 * out_channels)
            T: number of frames
            
        Returns:
            video: (N, out_channels, T, H, W)
        """
        return unpatchify_video(x, T, self.patch_size, self.out_channels)
    
    def forward(self, x, t, y):
        """
        Forward pass of VideoDiT.
        
        Args:
            x: (N, C, T, H, W) - video input (T frames of H×W images)
            t: (N,) - diffusion timestep for each video in batch
            y: (N,) - class label for each video in batch
            
        Returns:
            (N, out_channels, T, H, W) - predicted noise or velocity
            
        Shape transformations:
            1. Input: (N, C, T, H, W)
            2. After framewise_patch_embed: (N, T*P, hidden_size)
            3. After adding pos encodings: (N, T*P, hidden_size)
            4. After transformer blocks: (N, T*P, hidden_size)
            5. After final_layer: (N, T*P, patch_size^2 * out_channels)
            6. After unpatchify: (N, out_channels, T, H, W)
        """
        # Step 1: Apply patch embedding to each frame independently
        # Input: (N, C, T, H, W) → Output: (N, T*P, hidden_size)
        tokens, T_frames = framewise_patch_embed(self.x_embedder, x)
        
        # Step 2: Add spatial and temporal positional encodings
        # Tokens get both "where in frame" (spatial) and "which frame" (temporal) info
        tokens = add_spatiotemporal_pos(tokens, self.spatial_pos_embed, T_frames)
        
        # Step 3: Embed conditioning information (same as DiT)
        t_emb = self.t_embedder(t)                   # (N, hidden_size)
        y_emb = self.y_embedder(y, self.training)    # (N, hidden_size)
        c = t_emb + y_emb                            # (N, hidden_size)
        
        # Step 4: Apply transformer blocks
        # Attention is now over T*P tokens, naturally mixing spatial and temporal info
        for block in self.blocks:
            tokens = block(tokens, c)                # (N, T*P, hidden_size)
        
        # Step 5: Final layer - predict output for each patch
        tokens = self.final_layer(tokens, c)         # (N, T*P, patch_size^2 * out_channels)
        
        # Step 6: Reshape tokens back to video format
        video_out = self.unpatchify(tokens, T_frames)  # (N, out_channels, T, H, W)
        
        return video_out
    
    def forward_with_cfg(self, x, t, y, cfg_scale):
        """
        Forward pass with classifier-free guidance for video generation.
        
        Args:
            x: (N, C, T, H, W) - video input
            t: (N,) - diffusion timesteps
            y: (N,) - class labels (first half conditional, second half unconditional)
            cfg_scale: scalar for guidance strength
            
        Returns:
            (N, out_channels, T, H, W) - guided predictions
            
        This extends DiT's CFG to videos. The structure is the same:
        - Batch first half with itself
        - Get conditional and unconditional predictions
        - Interpolate: uncond + scale * (cond - uncond)
        """
        half = x[: len(x) // 2]
        combined = torch.cat([half, half], dim=0)
        model_out = self.forward(combined, t, y)
        
        # Apply classifier-free guidance on first 3 channels (or all in_channels)
        # This matches DiT's default behavior for compatibility
        eps, rest = model_out[:, :3], model_out[:, 3:]
        cond_eps, uncond_eps = torch.split(eps, len(eps) // 2, dim=0)
        half_eps = uncond_eps + cfg_scale * (cond_eps - uncond_eps)
        eps = torch.cat([half_eps, half_eps], dim=0)
        return torch.cat([eps, rest], dim=1)
