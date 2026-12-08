"""Sonar-echo-gated bearing-axial cross-attention fusion.

Addresses three failure modes identified on UXO 2024:
1. Camera-induced false positives on the 372 no-echo sonar frames:
   Gated by frozen sonar objectness probability (with a 3x3 local neighborhood
   max-pool so true echoes & weak echoes open the gate while pure-background
   no-echo frames keep camera injection suppressed near zero).
2. Unregistered camera->sonar geometry mismatch:
   Pools camera features vertically into bearing-axis column tokens and attends
   with 1D bearing-axis positional encodings + learnable Gaussian column prior,
   followed by output LayerNorm + non-zero LayerScale (preventing the gradient
   starvation fixed in CrossAttnFusion norm_out=True).
3. Exact D-inf identity fallback:
   Preserves raw sonar features on the residual path (no random sonar_proj on
   the identity branch), so ``cam_feats is None`` or ``camera_valid[i]==False``
   returns ``son_feats`` identically.
"""

from __future__ import annotations

import math
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .bearing_attn import sine_pe_1d


class EchoGatedBearingFusion(nn.Module):
    def __init__(
        self,
        cam_channels: List[int],
        sonar_channels: List[int],
        embed_dim: int = 128,
        num_heads: int = 4,
        layer_scale_init: float = 0.5,
        echo_tau_init: float = 0.10,
        echo_temp: float = 25.0,
        echo_pool_kernel: int = 3,
        sigma_norm_init: float = 0.22,
        dropout: float = 0.0,
    ):
        super().__init__()
        if len(cam_channels) != len(sonar_channels):
            raise ValueError("cam_channels and sonar_channels length mismatch")
        self.levels = len(cam_channels)
        self.embed_dim = int(embed_dim)
        self.num_heads = int(num_heads)
        self.echo_temp = float(echo_temp)
        self.echo_pool_kernel = int(echo_pool_kernel)

        self.cam_proj = nn.ModuleList(
            [nn.Conv2d(c, embed_dim, 1) for c in cam_channels]
        )
        self.cam_pool = nn.ModuleList(
            [nn.Conv2d(embed_dim, 1, 1) for _ in range(self.levels)]
        )
        # Query projection only (residual path stays raw sonar feature for exact D-inf identity)
        self.sonar_q_proj = nn.ModuleList(
            [nn.Conv2d(c, embed_dim, 1) for c in sonar_channels]
        )
        self.norm_q = nn.ModuleList(
            [nn.LayerNorm(embed_dim) for _ in range(self.levels)]
        )
        self.norm_kv = nn.ModuleList(
            [nn.LayerNorm(embed_dim) for _ in range(self.levels)]
        )
        self.attn = nn.ModuleList(
            [
                nn.MultiheadAttention(
                    embed_dim, num_heads, dropout=dropout, batch_first=True
                )
                for _ in range(self.levels)
            ]
        )
        self.norm_out = nn.ModuleList(
            [nn.LayerNorm(embed_dim) for _ in range(self.levels)]
        )
        self.out_proj = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(embed_dim, embed_dim * 2),
                    nn.SiLU(inplace=True),
                    nn.Linear(embed_dim * 2, sc),
                )
                for sc in sonar_channels
            ]
        )
        self.gamma = nn.ParameterList(
            [
                nn.Parameter(torch.full((sc,), float(layer_scale_init)))
                for sc in sonar_channels
            ]
        )

        # Learnable normalized column-band Gaussian prior width (in [0, 1] width units)
        self.log_sigma = nn.ParameterList(
            [
                nn.Parameter(torch.tensor(math.log(float(sigma_norm_init))))
                for _ in range(self.levels)
            ]
        )

        # Learnable echo gate threshold (clamped in [0.04, 0.35] during forward)
        self.echo_tau = nn.ParameterList(
            [
                nn.Parameter(torch.tensor(float(echo_tau_init)))
                for _ in range(self.levels)
            ]
        )

        # Fine-grained channel-spatial gate conditioned on [sonar_feat, sonar_obj]
        self.feat_gate = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(sc + 1, max(32, sc // 2), 1),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(max(32, sc // 2), sc, 1),
                )
                for sc in sonar_channels
            ]
        )
        self._last_gate_stats = None

    def _column_band_bias(self, level: int, ws: int, wc: int, device, dtype) -> Tensor:
        xs = (torch.arange(ws, device=device, dtype=torch.float32) + 0.5) / float(ws)
        xc = (torch.arange(wc, device=device, dtype=torch.float32) + 0.5) / float(wc)
        sigma = self.log_sigma[level].exp().clamp(0.05, 1.5)
        d2 = (xs[:, None] - xc[None, :]) ** 2
        return (-d2 / (2.0 * sigma * sigma)).to(dtype)

    def _compute_echo_gate(
        self,
        level: int,
        sf: Tensor,
        sonar_obj: Optional[Tensor],
    ) -> Tensor:
        b, _, hs, ws = sf.shape
        if sonar_obj is None:
            # Fallback if external caller omits sonar_obj: estimate from sonar feature norm
            p_obj = torch.sigmoid(sf.norm(dim=1, keepdim=True) - 1.0)
            p_local = p_obj
        else:
            p_obj = sonar_obj.detach().to(dtype=sf.dtype, device=sf.device)
            if p_obj.shape[-2:] != (hs, ws):
                p_obj = F.interpolate(p_obj, size=(hs, ws), mode="bilinear", align_corners=False)
            if self.echo_pool_kernel > 1:
                pad = self.echo_pool_kernel // 2
                p_local = F.max_pool2d(p_obj, kernel_size=self.echo_pool_kernel, stride=1, padding=pad)
            else:
                p_local = p_obj

        tau = self.echo_tau[level].clamp(0.04, 0.35)
        # Hard-floor background suppression: pure no-echo frames (p_local ~ 0.005) -> gate < 0.02
        g_prior = torch.sigmoid(self.echo_temp * (p_local - tau)) * (
            p_local / (p_local + tau * 0.5 + 1e-6)
        )
        g_feat = torch.sigmoid(self.feat_gate[level](torch.cat([sf, p_obj], dim=1)))
        return g_prior * g_feat

    def forward(
        self,
        cam_feats: Optional[List[Tensor]],
        son_feats: List[Tensor],
        camera_valid: Optional[Tensor] = None,
        sonar_obj: Optional[List[Tensor]] = None,
    ) -> List[Tensor]:
        if cam_feats is None:
            return [sf for sf in son_feats]

        out: List[Tensor] = []
        gate_frame_max = None
        gate_means = []
        for i, (cf, sf) in enumerate(zip(cam_feats, son_feats)):
            b, sc, hs, ws = sf.shape
            kv = self.cam_proj[i](cf)                                 # (B, E, Hc, Wc)
            w_h = self.cam_pool[i](kv).softmax(dim=2)                 # attention pool over Hc
            cols = (kv * w_h).sum(dim=2).transpose(1, 2)              # (B, Wc, E)
            wc = cols.shape[1]

            q = self.sonar_q_proj[i](sf)                              # (B, E, Hs, Ws)
            q_tok = q.flatten(2).transpose(1, 2)                      # (B, Hs*Ws, E)
            qn = self.norm_q[i](q_tok)
            kn = self.norm_kv[i](cols)

            pe_s = sine_pe_1d(ws, self.embed_dim, sf.device, qn.dtype)
            pe_c = sine_pe_1d(wc, self.embed_dim, sf.device, kn.dtype)
            qn = qn + pe_s[None].expand(hs, ws, self.embed_dim).reshape(1, hs * ws, self.embed_dim)
            kn = kn + pe_c[None]

            bias = self._column_band_bias(i, ws, wc, sf.device, qn.dtype)  # (Ws, Wc)
            bias_2d = bias[None].expand(hs, ws, wc).reshape(hs * ws, wc)
            attn_mask = bias_2d[None].expand(b * self.num_heads, -1, -1)

            att, _ = self.attn[i](qn, kn, cols, attn_mask=attn_mask, need_weights=False)
            att = self.norm_out[i](att)
            delta = self.out_proj[i](att) * self.gamma[i]             # (B, Hs*Ws, C_s)
            delta_map = delta.transpose(1, 2).reshape(b, sc, hs, ws)

            sobj_i = sonar_obj[i] if (sonar_obj is not None and i < len(sonar_obj)) else None
            echo_gate = self._compute_echo_gate(i, sf, sobj_i)
            with torch.no_grad():
                fmax = echo_gate.amax(dim=(1, 2, 3))
                gate_frame_max = fmax if gate_frame_max is None else torch.maximum(gate_frame_max, fmax)
                gate_means.append(float(echo_gate.mean().item()))
            delta_map = delta_map * echo_gate

            if camera_valid is not None:
                delta_map = delta_map * camera_valid.to(delta_map.dtype)[:, None, None, None]

            out.append(sf + delta_map)

        with torch.no_grad():
            if gate_frame_max is not None:
                active_mask = gate_frame_max >= 0.10
                if camera_valid is not None:
                    active_with_cam = active_mask & camera_valid.to(dtype=torch.bool, device=active_mask.device)
                else:
                    active_with_cam = active_mask
                self._last_gate_stats = {
                    "batch_size": int(gate_frame_max.numel()),
                    "active_frames": int(active_mask.sum().item()),
                    "active_with_cam_frames": int(active_with_cam.sum().item()),
                    "mean_gate": float(sum(gate_means) / max(1, len(gate_means))),
                    "max_gate_sum": float(gate_frame_max.sum().item()),
                }
        return out
