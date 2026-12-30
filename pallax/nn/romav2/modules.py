"""Composable Flax NNX modules for RoMa v2 (DINOv3 ViT-L, VGG19_BN, MatchTransformer, DPT, ConvRefiners)."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

from pallax._jax_compat import ensure_flax_jax_compat

ensure_flax_jax_compat()

from flax import nnx
import jax
import jax.numpy as jnp
import numpy as np

from pallax.nn.ops import (
    DepthwiseSeparableBlockStack,
    LayerNormF32,
    ModelBuffer,
    TCConv2d,
    TCConvTranspose2d,
    TCLinear,
    ViTBlockStack,
    bilinear_resize_nhwc,
    compute_dino_global_descriptor,
    fold_bn_conv,
    l2_normalize,
    max_pool_2x2_nhwc,
    oihw_to_hwio_np,
    stage_module_to_device,
    vit_block_forward,
    weight_np_dtype,
)
from pallax.nn.romav2.spec import (
    RoMaV2ArchSpec,
    _build_axial_rope_sincos,
    _get_normalized_grid_jax,
    _infer_romav2_dims,
    _pack_vit_block_stack,
    bhwc_grid_sample_zero_jax,
    local_correlation_scan_jax,
)


class RoMaV2DINOBackbone(nnx.Module):
    """Flax NNX DINOv3 ViT-L/16 backbone returning ``(f0, f1, global_desc)`` via single scan."""

    def __init__(
        self,
        patch_embed: TCConv2d,
        cls_tok: Any,
        storage_tok: Optional[Any],
        rope_periods: Any,
        blocks: ViTBlockStack,
        norm: LayerNormF32,
        *,
        patch_size: int = 16,
        layer_idx: Tuple[int, int] = (11, 17),
    ) -> None:
        self.patch_embed = patch_embed
        self.cls_tok = nnx.Param(cls_tok)
        self.storage_tok = nnx.Param(storage_tok) if storage_tok is not None else None
        self.rope_periods = ModelBuffer(rope_periods)
        self.blocks = blocks
        self.norm = norm
        self.patch_size = int(patch_size)
        self.layer_idx = (int(layer_idx[0]), int(layer_idx[1]))

    def __call__(
        self,
        img_nhwc: jax.Array,
        *,
        layer_idx: Optional[Tuple[int, int]] = None,
    ) -> Tuple[jax.Array, jax.Array, jax.Array]:
        B, H, W, _ = img_nhwc.shape
        ps = self.patch_size
        Hp, Wp = H // ps, W // ps
        patches = self.patch_embed(img_nhwc)
        D = patches.shape[-1]
        tokens = patches.reshape(B, Hp * Wp, D)
        cls_tok = jnp.broadcast_to(self.cls_tok[...], (B, 1, D))
        if self.storage_tok is not None:
            st = self.storage_tok[...]
            reg_tok = jnp.broadcast_to(st, (B, st.shape[1], D))
            x = jnp.concatenate([cls_tok, reg_tok, tokens], axis=1)
            prefix = 1 + int(st.shape[1])
        else:
            x = jnp.concatenate([cls_tok, tokens], axis=1)
            prefix = 1

        sin, cos = _build_axial_rope_sincos(Hp, Wp, self.rope_periods[...])
        h_last, h_l0, h_l1 = self.blocks.scan_capture_two(
            x,
            self.layer_idx if layer_idx is None else layer_idx,
            prefix=prefix,
            rope_sin=sin[None, :, None, :],
            rope_cos=cos[None, :, None, :],
        )

        f0 = self.norm(h_l0[:, prefix:, :]).reshape(B, Hp, Wp, D)
        f1 = self.norm(h_l1[:, prefix:, :]).reshape(B, Hp, Wp, D)
        h_last_n = self.norm(h_last)
        global_desc = compute_dino_global_descriptor(h_last_n[:, 0, :], h_last_n[:, prefix:, :])
        return f0, f1, global_desc

    @classmethod
    def from_state_dict(
        cls,
        sd: Dict[str, np.ndarray],
        spec: RoMaV2ArchSpec,
        *,
        layer_idx: Optional[Tuple[int, int]] = None,
        use_fp16_tc: bool = False,
        remat: bool = False,
        device_put: bool = True,
    ) -> "RoMaV2DINOBackbone":
        eff_layer_idx = (
            layer_idx
            if layer_idx is not None
            else (
                (11, 17)
                if spec.dino_depth >= 18
                else (max(0, spec.dino_depth // 2 - 1), max(0, spec.dino_depth - 1))
            )
        )
        layers = _pack_vit_block_stack(
            sd,
            "f.blocks",
            spec.dino_depth,
            spec.dino_dim,
            spec.dino_heads,
            use_fp16_tc=use_fp16_tc,
            has_layerscale=spec.has_dino_ls,
            masked_k_bias=True,
            device_put=False,
        )
        blocks = ViTBlockStack(
            layers,
            num_heads=spec.dino_heads,
            layer_norm_eps=1e-5,
            use_gated_mlp=False,
            use_fp16_tc=use_fp16_tc,
            remat=remat,
        )
        patch_embed = TCConv2d.from_pytorch(
            sd["f.patch_embed.proj.weight"],
            sd["f.patch_embed.proj.bias"],
            pad="VALID",
            stride=spec.dino_patch,
            use_fp16_tc=use_fp16_tc,
            device_put=False,
        )
        norm = LayerNormF32.from_pytorch(
            sd["f.norm.weight"], sd["f.norm.bias"], eps=1e-5, device_put=False
        )
        mod = cls(
            patch_embed=patch_embed,
            cls_tok=np.ascontiguousarray(sd["f.cls_token"], dtype=np.float32),
            storage_tok=(
                np.ascontiguousarray(sd["f.storage_tokens"], dtype=np.float32)
                if spec.dino_n_reg > 0
                else None
            ),
            rope_periods=np.ascontiguousarray(sd["f.rope_embed.periods"], dtype=np.float32),
            blocks=blocks,
            norm=norm,
            patch_size=spec.dino_patch,
            layer_idx=eff_layer_idx,
        )
        return stage_module_to_device(mod) if device_put else mod


class RoMaV2VGG19Fine(nnx.Module):
    """Flax NNX VGG19_BN[:27] fine pyramid returning ``(v1, v2, v4)`` NHWC feature maps."""

    def __init__(
        self,
        s1: Sequence[TCConv2d],
        s2: Sequence[TCConv2d],
        s4: Sequence[TCConv2d],
    ) -> None:
        self.s1 = nnx.List(s1)
        self.s2 = nnx.List(s2)
        self.s4 = nnx.List(s4)

    def __call__(self, img_nhwc: jax.Array) -> Tuple[jax.Array, jax.Array, jax.Array]:
        x = img_nhwc.astype(jnp.float32)
        for c in self.s1:
            x = jax.nn.relu(c(x))
        f1 = x
        x = max_pool_2x2_nhwc(x)
        for c in self.s2:
            x = jax.nn.relu(c(x))
        f2 = x
        x = max_pool_2x2_nhwc(x)
        for c in self.s4:
            x = jax.nn.relu(c(x))
        f4 = x
        return f1, f2, f4

    @classmethod
    def from_state_dict(
        cls,
        sd: Dict[str, np.ndarray],
        *,
        use_fp16_tc: bool = False,
        device_put: bool = True,
    ) -> "RoMaV2VGG19Fine":
        def _conv(idx: int) -> TCConv2d:
            p = f"refiner_features.layers.{idx}"
            bn = f"refiner_features.layers.{idx + 1}"
            return TCConv2d.from_folded_bn(
                sd[f"{p}.weight"],
                sd.get(f"{p}.bias"),
                sd[f"{bn}.weight"],
                sd[f"{bn}.bias"],
                sd[f"{bn}.running_mean"],
                sd[f"{bn}.running_var"],
                eps=1e-5,
                pad=1,
                use_fp16_tc=use_fp16_tc,
                device_put=False,
            )

        mod = cls(
            s1=[_conv(0), _conv(3)],
            s2=[_conv(7), _conv(10)],
            s4=[_conv(14), _conv(17), _conv(20), _conv(23)],
        )
        return stage_module_to_device(mod) if device_put else mod


class RoMaV2DPTRefineUnit(nnx.Module):
    """Single DPT FeatureFusionBlock with exact in-place-ReLU RCU semantics."""

    def __init__(
        self,
        rcu1_c1: Optional[TCConv2d],
        rcu1_c2: Optional[TCConv2d],
        rcu2_c1: TCConv2d,
        rcu2_c2: TCConv2d,
        out_conv: TCConv2d,
    ) -> None:
        self.rcu1_c1 = rcu1_c1
        self.rcu1_c2 = rcu1_c2
        self.rcu2_c1 = rcu2_c1
        self.rcu2_c2 = rcu2_c2
        self.out_conv = out_conv

    @staticmethod
    def _rcu(x: jax.Array, c1: TCConv2d, c2: TCConv2d) -> jax.Array:
        # Official RoMaV2 / Depth-Anything-V2 uses `nn.ReLU(inplace=True)`, which mutates
        # the skip tensor `x` in place before the residual add (`out + relu(x)`).
        xr = jax.nn.relu(x)
        return c2(jax.nn.relu(c1(xr))) + xr

    def __call__(
        self,
        x0: jax.Array,
        x1: Optional[jax.Array] = None,
        *,
        target_hw: Optional[Tuple[int, int]] = None,
    ) -> jax.Array:
        y = x0 + self._rcu(x1, self.rcu1_c1, self.rcu1_c2) if (x1 is not None and self.rcu1_c1 is not None and self.rcu1_c2 is not None) else x0
        y = self._rcu(y, self.rcu2_c1, self.rcu2_c2)
        th, tw = (y.shape[1] * 2, y.shape[2] * 2) if target_hw is None else target_hw
        y = bilinear_resize_nhwc(y, th, tw, align_corners=True)
        return self.out_conv(y)

    @classmethod
    def from_state_dict(
        cls,
        sd: Dict[str, np.ndarray],
        prefix: str,
        *,
        has_rcu1: bool,
        use_fp16_tc: bool = False,
        device_put: bool = True,
    ) -> "RoMaV2DPTRefineUnit":
        def _c(sub: str, pad: int) -> TCConv2d:
            return TCConv2d.from_pytorch(
                sd[f"{prefix}.{sub}.weight"],
                sd[f"{prefix}.{sub}.bias"],
                pad=pad,
                use_fp16_tc=use_fp16_tc,
                device_put=False,
            )

        mod = cls(
            rcu1_c1=_c("resConfUnit1.conv1", 1) if has_rcu1 else None,
            rcu1_c2=_c("resConfUnit1.conv2", 1) if has_rcu1 else None,
            rcu2_c1=_c("resConfUnit2.conv1", 1),
            rcu2_c2=_c("resConfUnit2.conv2", 1),
            out_conv=_c("out_conv", 0),
        )
        return stage_module_to_device(mod) if device_put else mod


class RoMaV2DPTHead(nnx.Module):
    """Flax NNX DPTHead decoding coarse ``(warp [B, out_h, out_w, 2], conf_logit [B, out_h, out_w, C])``."""

    def __init__(
        self,
        norm: LayerNormF32,
        projects: Sequence[TCConv2d],
        resize0: TCConvTranspose2d,
        resize1: TCConvTranspose2d,
        resize3: TCConv2d,
        layer_rn: Sequence[TCConv2d],
        refinenets: Sequence[RoMaV2DPTRefineUnit],
        out_c1: TCConv2d,
        out_c2_0: TCConv2d,
        out_c2_2: TCConv2d,
    ) -> None:
        self.norm = norm
        self.projects = nnx.List(projects)
        self.resize0 = resize0
        self.resize1 = resize1
        self.resize3 = resize3
        self.layer_rn = nnx.List(layer_rn)
        self.refinenets = nnx.List(refinenets)
        self.out_c1 = out_c1
        self.out_c2_0 = out_c2_0
        self.out_c2_2 = out_c2_2

    def __call__(
        self,
        f0: jax.Array,
        f1_fused: jax.Array,
        *,
        out_h: Optional[int] = None,
        out_w: Optional[int] = None,
    ) -> Tuple[jax.Array, jax.Array]:
        _B, Hp, Wp, _D = f0.shape
        th_out = Hp * 4 if out_h is None else int(out_h)
        tw_out = Wp * 4 if out_w is None else int(out_w)

        # Normalize each distinct feature tensor once (avoiding 2x duplicate LayerNorm work)
        f0_n = self.norm(f0)
        f1_n = self.norm(f1_fused)
        p0 = self.resize0(self.projects[0](f0_n))
        p1 = self.resize1(self.projects[1](f0_n))
        p2 = self.projects[2](f1_n)
        p3 = self.resize3(self.projects[3](f1_n))

        r1 = self.layer_rn[0](p0)
        r2 = self.layer_rn[1](p1)
        r3 = self.layer_rn[2](p2)
        r4 = self.layer_rn[3](p3)

        path4 = self.refinenets[3](r4, None, target_hw=(r3.shape[1], r3.shape[2]))
        path3 = self.refinenets[2](path4, r3, target_hw=(r2.shape[1], r2.shape[2]))
        path2 = self.refinenets[1](path3, r2, target_hw=(r1.shape[1], r1.shape[2]))
        path1 = self.refinenets[0](path2, r1, target_hw=None)

        out = self.out_c1(path1)
        out = bilinear_resize_nhwc(out, th_out, tw_out, align_corners=True)
        out = self.out_c2_2(jax.nn.relu(self.out_c2_0(out)))
        return out[..., :2], out[..., 2:]

    @classmethod
    def from_state_dict(
        cls,
        sd: Dict[str, np.ndarray],
        *,
        use_fp16_tc: bool = False,
        device_put: bool = True,
    ) -> "RoMaV2DPTHead":
        hp = "matcher.head"

        def _c(key: str, pad: int = 0, stride: int = 1, has_b: bool = True) -> TCConv2d:
            return TCConv2d.from_pytorch(
                sd[f"{hp}.{key}.weight"],
                sd[f"{hp}.{key}.bias"] if has_b else None,
                pad=pad,
                stride=stride,
                use_fp16_tc=use_fp16_tc,
                device_put=False,
            )

        mod = cls(
            norm=LayerNormF32.from_pytorch(sd[f"{hp}.norm.weight"], sd[f"{hp}.norm.bias"], eps=1e-5, device_put=False),
            projects=[_c(f"projects.{i}", pad=0) for i in range(4)],
            resize0=TCConvTranspose2d.from_pytorch(
                sd[f"{hp}.resize_layers.0.weight"],
                sd[f"{hp}.resize_layers.0.bias"],
                use_fp16_tc=use_fp16_tc,
                device_put=False,
            ),
            resize1=TCConvTranspose2d.from_pytorch(
                sd[f"{hp}.resize_layers.1.weight"],
                sd[f"{hp}.resize_layers.1.bias"],
                use_fp16_tc=use_fp16_tc,
                device_put=False,
            ),
            resize3=_c("resize_layers.3", pad=1, stride=2),
            layer_rn=[_c(f"scratch.layer{i + 1}_rn", pad=1, has_b=False) for i in range(4)],
            refinenets=[
                RoMaV2DPTRefineUnit.from_state_dict(
                    sd, f"{hp}.scratch.refinenet{r_idx}", has_rcu1=(r_idx < 4), use_fp16_tc=use_fp16_tc, device_put=False
                )
                for r_idx in (1, 2, 3, 4)
            ],
            out_c1=_c("scratch.output_conv1", pad=1),
            out_c2_0=_c("scratch.output_conv2.0", pad=1),
            out_c2_2=_c("scratch.output_conv2.2", pad=0),
        )
        return stage_module_to_device(mod) if device_put else mod


class RoMaV2Matcher(nnx.Module):
    """Flax NNX Multi-View MatchTransformer + Cosine Fourier Correlation + DPTHead."""

    def __init__(
        self,
        omega: Any,
        scale: Any,
        temp: Any,
        rope_periods: Any,
        proj_in: TCLinear,
        proj_out: TCLinear,
        norm: LayerNormF32,
        even_blocks: ViTBlockStack,
        odd_blocks: ViTBlockStack,
        dpt: RoMaV2DPTHead,
        *,
        mv_heads: int,
        patch_size: int = 16,
        bidirectional: bool = False,
        use_fp16_tc: bool = False,
        remat: bool = False,
    ) -> None:
        self.omega = ModelBuffer(omega)
        self.scale = nnx.Param(scale)
        self.temp = nnx.Param(temp)
        self.rope_periods = ModelBuffer(rope_periods)
        self.proj_in = proj_in
        self.proj_out = proj_out
        self.norm = norm
        self.even_blocks = even_blocks
        self.odd_blocks = odd_blocks
        self.dpt = dpt
        self.mv_heads = int(mv_heads)
        self.patch_size = int(patch_size)
        self.bidirectional = bool(bidirectional)
        self.use_fp16_tc = bool(use_fp16_tc)
        self.remat = bool(remat)

    def __call__(
        self,
        f0_A: jax.Array,
        f1_A: jax.Array,
        f0_B: jax.Array,
        f1_B: jax.Array,
        *,
        bidir: Optional[bool] = None,
        bidirectional: Optional[bool] = None,
    ) -> Tuple[jax.Array, jax.Array, Optional[jax.Array], Optional[jax.Array]]:
        do_bidir = (
            bool(bidirectional)
            if bidirectional is not None
            else (self.bidirectional if bidir is None else bool(bidir))
        )
        B, Hp, Wp, D_feat = f0_A.shape
        T = Hp * Wp
        use_fp16 = self.use_fp16_tc

        # Stage 1: Multi-View MatchTransformer (even: cross-view NO RoPE; odd: per-view WITH RoPE)
        x_pair = jnp.stack(
            [
                jnp.concatenate([f0_A, f1_A], axis=-1),
                jnp.concatenate([f0_B, f1_B], axis=-1),
            ],
            axis=1,
        )
        h = self.proj_in(x_pair.reshape(B, 2 * T, 2 * D_feat))
        C_mv = h.shape[-1]

        sin_one, cos_one = _build_axial_rope_sincos(Hp, Wp, self.rope_periods[...])
        sin_self = sin_one[None, :, None, :]
        cos_self = cos_one[None, :, None, :]

        even_dict = self.even_blocks.as_scan_dict()
        odd_dict = self.odd_blocks.as_scan_dict()

        def mv_pair_step(h_cur, pair_w):
            lw_e, lw_o = pair_w
            # Even: joint cross-view attention, no RoPE
            h_cur = vit_block_forward(
                h_cur, lw_e, num_heads=self.mv_heads, eps=1e-6, use_fp16_tc=use_fp16,
            )
            # Odd: per-view self-attention, with 2D axial RoPE
            h_pv = h_cur.reshape(B * 2, T, C_mv)
            h_pv = vit_block_forward(
                h_pv, lw_o, num_heads=self.mv_heads, eps=1e-6, use_fp16_tc=use_fp16,
                rope_sin=sin_self, rope_cos=cos_self, rope_prefix=0,
            )
            return h_pv.reshape(B, 2 * T, C_mv), None

        step_fn = jax.checkpoint(mv_pair_step) if self.remat else mv_pair_step
        h, _ = jax.lax.scan(step_fn, h, (even_dict, odd_dict))
        f_mv_AB = self.proj_out(self.norm(h)).reshape(B, 2, Hp, Wp, D_feat)
        f_mv_A = f_mv_AB[:, 0].astype(jnp.float32)
        f_mv_B = f_mv_AB[:, 1].astype(jnp.float32)

        # Stage 2: Cosine Correlation Fourier Match Embeddings ([sin, cos], shared logits for bidir=True)
        grid = _get_normalized_grid_jax(B, Hp, Wp)
        x_emb = jnp.matmul(grid.reshape(B, T, 2), (self.scale[...] * self.omega[...]).T)
        pos_emb = jnp.concatenate([jnp.sin(x_emb), jnp.cos(x_emb)], axis=-1)
        temp = self.temp[...].astype(jnp.float32)

        fa_n = l2_normalize(f_mv_A.reshape(B, T, D_feat), axis=-1, eps=1e-12)
        fb_n = l2_normalize(f_mv_B.reshape(B, T, D_feat), axis=-1, eps=1e-12)
        logits_ab = jnp.matmul(fa_n, jnp.swapaxes(fb_n, -1, -2)) / temp
        emb_AB = jnp.matmul(jax.nn.softmax(logits_ab, axis=-1), pos_emb).reshape(B, Hp, Wp, D_feat)

        out_h = (Hp * self.patch_size) // 4
        out_w = (Wp * self.patch_size) // 4
        f0_A_f = f0_A.astype(jnp.float32)
        f1_A_f = f1_A.astype(jnp.float32)
        if not do_bidir:
            w_ab, c_ab = self.dpt(f0_A_f, f1_A_f + f_mv_A + emb_AB, out_h=out_h, out_w=out_w)
            return w_ab, c_ab, None, None

        emb_BA = jnp.matmul(jax.nn.softmax(jnp.swapaxes(logits_ab, -1, -2), axis=-1), pos_emb).reshape(
            B, Hp, Wp, D_feat
        )
        f0_both = jnp.concatenate([f0_A_f, f0_B.astype(jnp.float32)], axis=0)
        f1_both = jnp.concatenate([f1_A_f + f_mv_A + emb_AB, f1_B.astype(jnp.float32) + f_mv_B + emb_BA], axis=0)
        w_both, c_both = self.dpt(f0_both, f1_both, out_h=out_h, out_w=out_w)
        return w_both[:B], c_both[:B], w_both[B:], c_both[B:]

    @classmethod
    def from_state_dict(
        cls,
        sd: Dict[str, np.ndarray],
        spec: RoMaV2ArchSpec,
        *,
        bidirectional: bool = False,
        use_fp16_tc: bool = False,
        remat: bool = False,
        device_put: bool = True,
    ) -> "RoMaV2Matcher":
        all_mv = _pack_vit_block_stack(
            sd,
            "matcher.mv_vit.blocks",
            spec.mv_depth,
            spec.mv_dim,
            spec.mv_heads,
            use_fp16_tc=use_fp16_tc,
            has_layerscale=spec.has_mv_ls,
            masked_k_bias=False,
            device_put=False,
        )
        even_mv = {k: v[0::2] for k, v in all_mv.items()}
        odd_mv = {k: v[1::2] for k, v in all_mv.items()}
        mod = cls(
            omega=np.ascontiguousarray(sd["matcher.omega"], dtype=np.float32),
            scale=np.asarray(sd["matcher.scale"], dtype=np.float32),
            temp=np.asarray(sd["matcher.temp"], dtype=np.float32),
            rope_periods=np.ascontiguousarray(sd["matcher.mv_vit.rope_embed.periods"], dtype=np.float32),
            proj_in=TCLinear.from_pytorch(
                sd["matcher.mv_vit.projector.weight"],
                sd["matcher.mv_vit.projector.bias"],
                use_fp16_tc=use_fp16_tc,
                device_put=False,
            ),
            proj_out=TCLinear.from_pytorch(
                sd["matcher.mv_vit.output_projector.weight"],
                sd["matcher.mv_vit.output_projector.bias"],
                use_fp16_tc=use_fp16_tc,
                device_put=False,
            ),
            norm=LayerNormF32.from_pytorch(
                sd["matcher.mv_vit.norm.weight"],
                sd["matcher.mv_vit.norm.bias"],
                eps=1e-6,
                device_put=False,
            ),
            even_blocks=ViTBlockStack(
                even_mv, num_heads=spec.mv_heads, layer_norm_eps=1e-6, use_fp16_tc=use_fp16_tc
            ),
            odd_blocks=ViTBlockStack(
                odd_mv, num_heads=spec.mv_heads, layer_norm_eps=1e-6, use_fp16_tc=use_fp16_tc
            ),
            dpt=RoMaV2DPTHead.from_state_dict(sd, use_fp16_tc=use_fp16_tc, device_put=False),
            mv_heads=spec.mv_heads,
            patch_size=spec.dino_patch,
            bidirectional=bidirectional,
            use_fp16_tc=use_fp16_tc,
            remat=remat,
        )
        return stage_module_to_device(mod) if device_put else mod


class RoMaV2ConvRefiner(nnx.Module):
    """Single-scale RoMa v2 ConvRefiner (scale 4, 2, or 1) with scanned hidden blocks."""

    def __init__(
        self,
        proj: TCLinear,
        disp_emb: TCConv2d,
        b1_dw: TCConv2d,
        b1_pw: TCConv2d,
        hidden_blocks: DepthwiseSeparableBlockStack,
        warp_head: TCConv2d,
        conf_head: TCConv2d,
        *,
        local_corr_radius: Optional[int],
        scale: int,
        refine_init: float = 4.0,
    ) -> None:
        self.proj = proj
        self.disp_emb = disp_emb
        self.b1_dw = b1_dw
        self.b1_pw = b1_pw
        self.hidden_blocks = hidden_blocks
        self.warp_head = warp_head
        self.conf_head = conf_head
        self.local_corr_radius = local_corr_radius
        self.scale = int(scale)
        self.refine_init = float(refine_init)

    def __call__(
        self,
        fA: jax.Array,
        fB: jax.Array,
        warp: jax.Array,
        conf: jax.Array,
        *,
        scale_factor_xy: Optional[jax.Array] = None,
    ) -> Tuple[jax.Array, jax.Array]:
        B, H, W, _ = fA.shape
        prev_warp = warp.astype(jnp.float32)
        if prev_warp.shape[1] != H or prev_warp.shape[2] != W:
            prev_warp = bilinear_resize_nhwc(prev_warp, H, W, align_corners=False)
        prev_conf = conf.astype(jnp.float32)
        if prev_conf.shape[1] != H or prev_conf.shape[2] != W:
            prev_conf = bilinear_resize_nhwc(prev_conf, H, W, align_corners=False)

        fA_p = self.proj(fA)
        fB_p = self.proj(fB)
        fBA_p = bhwc_grid_sample_zero_jax(fB_p, prev_warp)

        coords = _get_normalized_grid_jax(B, H, W)
        disp_in = prev_warp - coords
        if scale_factor_xy is not None:
            disp_in = disp_in * scale_factor_xy[None, None, None, :]
        emb_disp = self.disp_emb(disp_in)

        if self.local_corr_radius is not None:
            corr = local_correlation_scan_jax(fA_p, fB_p, prev_warp, self.local_corr_radius, nhwc=True)
            feat = jnp.concatenate([fA_p, fBA_p, emb_disp, corr], axis=-1)
        else:
            feat = jnp.concatenate([fA_p, fBA_p, emb_disp], axis=-1)

        y = self.b1_pw(jax.nn.relu(self.b1_dw(feat)))
        y = self.hidden_blocks(y)

        disp = self.warp_head(y)
        dconf = self.conf_head(y)

        wh_scale = jnp.asarray([float(W), float(H)], dtype=jnp.float32)[None, None, None, :] * jnp.float32(
            self.refine_init
        )
        warp_out = prev_warp + disp / wh_scale

        chol_eps = jnp.float32(1e-6)
        l00 = jax.nn.softplus(dconf[..., 1]) + chol_eps
        l10 = dconf[..., 2]
        l11 = jax.nn.softplus(dconf[..., 3]) + chol_eps
        delta = jnp.stack([dconf[..., 0], l00 * l00, l00 * l10, l10 * l10 + l11 * l11], axis=-1)

        if prev_conf.shape[-1] == 4:
            conf_out = prev_conf + delta
        else:
            pad = jnp.zeros_like(delta).at[..., :1].set(prev_conf[..., :1])
            conf_out = pad + delta
        return warp_out, conf_out

    @classmethod
    def from_state_dict(
        cls,
        sd: Dict[str, np.ndarray],
        scale: int,
        n_hid: int,
        *,
        use_fp16_tc: bool = False,
        device_put: bool = True,
    ) -> "RoMaV2ConvRefiner":
        rp = f"refiners.{scale}"
        w_np_dt = weight_np_dtype(use_fp16_tc)

        def _fold_dw(bp: str) -> Tuple[np.ndarray, np.ndarray]:
            return fold_bn_conv(
                sd[f"{bp}.conv_depthwise.weight"],
                sd.get(f"{bp}.conv_depthwise.bias"),
                sd[f"{bp}.norm.weight"],
                sd[f"{bp}.norm.bias"],
                sd[f"{bp}.norm.running_mean"],
                sd[f"{bp}.norm.running_var"],
                eps=1e-5,
            )

        b1_dw_w_np, b1_dw_b_np = _fold_dw(f"{rp}.block1")
        hidden_dim = int(b1_dw_w_np.shape[0])
        k_pad = int(b1_dw_w_np.shape[2]) // 2
        b1_dw = TCConv2d(
            oihw_to_hwio_np(b1_dw_w_np, dtype=w_np_dt),
            np.ascontiguousarray(b1_dw_b_np, dtype=np.float32),
            pad=k_pad,
            groups=hidden_dim,
            use_fp16_tc=use_fp16_tc,
        )
        b1_pw = TCConv2d.from_pytorch(
            sd[f"{rp}.block1.conv_pointwise.weight"],
            sd[f"{rp}.block1.conv_pointwise.bias"],
            pad=0,
            use_fp16_tc=use_fp16_tc,
            device_put=False,
        )

        h_dw_w, h_dw_b, h_pw_w, h_pw_b = [], [], [], []
        for hi in range(n_hid):
            hp = f"{rp}.hidden_blocks.{hi}"
            dw_w, dw_b = _fold_dw(hp)
            h_dw_w.append(oihw_to_hwio_np(dw_w, dtype=w_np_dt))
            h_dw_b.append(dw_b.astype(np.float32, copy=False))
            h_pw_w.append(oihw_to_hwio_np(sd[f"{hp}.conv_pointwise.weight"], dtype=w_np_dt))
            h_pw_b.append(sd[f"{hp}.conv_pointwise.bias"].astype(np.float32, copy=False))

        if n_hid > 0:
            hid_dw_w = np.stack(h_dw_w, axis=0)
            hid_dw_b = np.stack(h_dw_b, axis=0)
            hid_pw_w = np.stack(h_pw_w, axis=0)
            hid_pw_b = np.stack(h_pw_b, axis=0)
        else:
            b1_dw_hwio = oihw_to_hwio_np(b1_dw_w_np, dtype=w_np_dt)
            b1_pw_hwio = oihw_to_hwio_np(sd[f"{rp}.block1.conv_pointwise.weight"], dtype=w_np_dt)
            hid_dw_w = np.zeros((0, *b1_dw_hwio.shape), dtype=w_np_dt)
            hid_dw_b = np.zeros((0, hidden_dim), dtype=np.float32)
            hid_pw_w = np.zeros((0, *b1_pw_hwio.shape), dtype=w_np_dt)
            hid_pw_b = np.zeros((0, hidden_dim), dtype=np.float32)

        lcr_map = {4: 3, 2: 1, 1: None}
        hidden_blocks = DepthwiseSeparableBlockStack(
            hid_dw_w,
            hid_dw_b,
            hid_pw_w,
            hid_pw_b,
            hidden_dim=hidden_dim,
            k_pad=k_pad,
            use_fp16_tc=use_fp16_tc,
        )
        mod = cls(
            proj=TCLinear.from_pytorch(
                sd[f"{rp}.proj.weight"], sd[f"{rp}.proj.bias"], use_fp16_tc=use_fp16_tc, device_put=False
            ),
            disp_emb=TCConv2d.from_pytorch(
                sd[f"{rp}.disp_emb.weight"], sd[f"{rp}.disp_emb.bias"], pad=0, use_fp16_tc=use_fp16_tc, device_put=False
            ),
            b1_dw=b1_dw,
            b1_pw=b1_pw,
            hidden_blocks=hidden_blocks,
            warp_head=TCConv2d.from_pytorch(
                sd[f"{rp}.warp_head.weight"], sd[f"{rp}.warp_head.bias"], pad=0, use_fp16_tc=use_fp16_tc, device_put=False
            ),
            conf_head=TCConv2d.from_pytorch(
                sd[f"{rp}.confidence_head.weight"],
                sd[f"{rp}.confidence_head.bias"],
                pad=0,
                use_fp16_tc=use_fp16_tc,
                device_put=False,
            ),
            local_corr_radius=lcr_map[scale],
            scale=scale,
        )
        return stage_module_to_device(mod) if device_put else mod


class RoMaV2RefinerPyramid(nnx.Module):
    """Progressive 4 -> 2 -> 1 Flax NNX ConvRefiner pyramid."""

    def __init__(
        self,
        refiners: Dict[str, RoMaV2ConvRefiner],
        *,
        anchor_width: float = 512.0,
        anchor_height: float = 512.0,
    ) -> None:
        self.refiners = nnx.Dict(refiners)
        self.anchor_width = float(anchor_width)
        self.anchor_height = float(anchor_height)

    def __call__(
        self,
        warp: jax.Array,
        conf: jax.Array,
        f4A: jax.Array,
        f2A: jax.Array,
        f1A: jax.Array,
        f4B: jax.Array,
        f2B: jax.Array,
        f1B: jax.Array,
        *,
        zero_out_precision_at_4: bool = False,
    ) -> Tuple[jax.Array, jax.Array]:
        H_full, W_full = f1A.shape[1], f1A.shape[2]
        sf = jnp.asarray([float(W_full) / self.anchor_width, float(H_full) / self.anchor_height], dtype=jnp.float32)

        w, c = warp.astype(jnp.float32), conf.astype(jnp.float32)
        if zero_out_precision_at_4 and c.shape[-1] > 1:
            c = c.at[..., 1:].set(jnp.float32(0.0))
        w, c = self.refiners["4"](f4A, f4B, w, c, scale_factor_xy=sf)
        w, c = self.refiners["2"](f2A, f2B, w, c, scale_factor_xy=sf)
        w, c = self.refiners["1"](f1A, f1B, w, c, scale_factor_xy=sf)
        return w, c

    @classmethod
    def from_state_dict(
        cls,
        sd: Dict[str, np.ndarray],
        spec: RoMaV2ArchSpec,
        *,
        anchor_width: float = 512.0,
        anchor_height: float = 512.0,
        use_fp16_tc: bool = False,
        device_put: bool = True,
    ) -> "RoMaV2RefinerPyramid":
        refiners = {
            str(ps): RoMaV2ConvRefiner.from_state_dict(
                sd, ps, spec.ref_hidden_for(ps), use_fp16_tc=use_fp16_tc, device_put=False
            )
            for ps in (4, 2, 1)
        }
        mod = cls(refiners, anchor_width=anchor_width, anchor_height=anchor_height)
        return stage_module_to_device(mod) if device_put else mod


class RoMaV2(nnx.Module):
    """Composable top-level Flax NNX RoMa v2 dense matcher (DINOv3 + VGG19 + MatchTransformer + Refiners)."""

    def __init__(
        self,
        spec: RoMaV2ArchSpec,
        dino: RoMaV2DINOBackbone,
        matcher: RoMaV2Matcher,
        vgg: RoMaV2VGG19Fine,
        refiner_pyramid: RoMaV2RefinerPyramid,
        *,
        bidirectional: bool = False,
        use_fp16_tc: bool = False,
    ) -> None:
        self.spec = spec
        self.dino = dino
        self.matcher = matcher
        self.vgg = vgg
        self.refiner_pyramid = refiner_pyramid
        self.bidirectional = bool(bidirectional)
        self.use_fp16_tc = bool(use_fp16_tc)

    def encode_dino(self, img_nhwc: jax.Array) -> Tuple[jax.Array, jax.Array, jax.Array]:
        return self.dino(img_nhwc)

    def encode_vgg(self, img_nhwc: jax.Array) -> Tuple[jax.Array, jax.Array, jax.Array]:
        return self.vgg(img_nhwc)

    def match_coarse(
        self,
        f0_A: jax.Array,
        f1_A: jax.Array,
        f0_B: jax.Array,
        f1_B: jax.Array,
        *,
        bidir: Optional[bool] = None,
    ) -> Tuple[jax.Array, jax.Array, Optional[jax.Array], Optional[jax.Array]]:
        return self.matcher(
            f0_A, f1_A, f0_B, f1_B, bidir=(self.bidirectional if bidir is None else bool(bidir))
        )

    def refine(
        self,
        warp: jax.Array,
        conf: jax.Array,
        f4A: jax.Array,
        f2A: jax.Array,
        f1A: jax.Array,
        f4B: jax.Array,
        f2B: jax.Array,
        f1B: jax.Array,
        *,
        zero_out_precision_at_4: bool = False,
    ) -> Tuple[jax.Array, jax.Array]:
        return self.refiner_pyramid(
            warp, conf, f4A, f2A, f1A, f4B, f2B, f1B, zero_out_precision_at_4=zero_out_precision_at_4
        )

    def __call__(
        self,
        img_a_nhwc: jax.Array,
        img_b_nhwc: jax.Array,
        *,
        bidirectional: Optional[bool] = None,
    ) -> Tuple[jax.Array, jax.Array, Optional[jax.Array], Optional[jax.Array]]:
        """End-to-end differentiable forward pass returning ``(warp_ab, conf_ab, warp_ba, conf_ba)``."""
        bidir = self.bidirectional if bidirectional is None else bool(bidirectional)
        if img_a_nhwc.shape == img_b_nhwc.shape:
            B = img_a_nhwc.shape[0]
            ab = jnp.concatenate([img_a_nhwc, img_b_nhwc], axis=0)
            f0_ab, f1_ab, _g = self.dino(ab)
            v1_ab, v2_ab, v4_ab = self.vgg(ab)
            f0_a, f0_b = f0_ab[:B], f0_ab[B:]
            f1_a, f1_b = f1_ab[:B], f1_ab[B:]
            v1_a, v1_b = v1_ab[:B], v1_ab[B:]
            v2_a, v2_b = v2_ab[:B], v2_ab[B:]
            v4_a, v4_b = v4_ab[:B], v4_ab[B:]
        else:
            f0_a, f1_a, _g_a = self.dino(img_a_nhwc)
            f0_b, f1_b, _g_b = self.dino(img_b_nhwc)
            v1_a, v2_a, v4_a = self.vgg(img_a_nhwc)
            v1_b, v2_b, v4_b = self.vgg(img_b_nhwc)

        cw_ab, cc_ab, cw_ba, cc_ba = self.matcher(f0_a, f1_a, f0_b, f1_b, bidir=bidir)
        w_ab, c_ab = self.refiner_pyramid(cw_ab, cc_ab, v4_a, v2_a, v1_a, v4_b, v2_b, v1_b)
        if not bidir:
            return w_ab, c_ab, None, None
        assert cw_ba is not None and cc_ba is not None
        w_ba, c_ba = self.refiner_pyramid(cw_ba, cc_ba, v4_b, v2_b, v1_b, v4_a, v2_a, v1_a)
        return w_ab, c_ab, w_ba, c_ba

    @classmethod
    def from_state_dict(
        cls,
        state_dict: Dict[str, np.ndarray],
        *,
        bidirectional: bool = False,
        use_fp16_tc: bool = False,
        remat: bool = False,
    ) -> "RoMaV2":
        """Build full Flax NNX :class:`RoMaV2` from a PyTorch ``romav2.0.1.pt`` state_dict."""
        spec = _infer_romav2_dims(state_dict)
        layer_idx = (
            (11, 17)
            if spec.dino_depth >= 18
            else (max(0, spec.dino_depth // 2 - 1), max(0, spec.dino_depth - 1))
        )
        model = cls(
            spec=spec,
            dino=RoMaV2DINOBackbone.from_state_dict(
                state_dict, spec, layer_idx=layer_idx, use_fp16_tc=use_fp16_tc, remat=remat, device_put=False
            ),
            matcher=RoMaV2Matcher.from_state_dict(
                state_dict, spec, bidirectional=bidirectional, use_fp16_tc=use_fp16_tc, remat=remat, device_put=False
            ),
            vgg=RoMaV2VGG19Fine.from_state_dict(state_dict, use_fp16_tc=use_fp16_tc, device_put=False),
            refiner_pyramid=RoMaV2RefinerPyramid.from_state_dict(
                state_dict, spec, use_fp16_tc=use_fp16_tc, device_put=False
            ),
            bidirectional=bidirectional,
            use_fp16_tc=use_fp16_tc,
        )
        return stage_module_to_device(model)


__all__ = [
    "RoMaV2",
    "RoMaV2ConvRefiner",
    "RoMaV2DINOBackbone",
    "RoMaV2DPTHead",
    "RoMaV2DPTRefineUnit",
    "RoMaV2Matcher",
    "RoMaV2RefinerPyramid",
    "RoMaV2VGG19Fine",
]
