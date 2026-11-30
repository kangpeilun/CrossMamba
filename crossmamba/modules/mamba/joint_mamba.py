import torch
from torch import nn
import math
from crossmamba.modules.mamba.glu import GLU_3, GLU
from mamba_ssm import Mamba
from functools import partial
from crossmamba.modules.mamba.block_scan import Block as ScanBlock
from crossmamba.modules.mamba.serialization import Point
from timm.models.layers import trunc_normal_, DropPath

try:
    from mamba_ssm.ops.triton.layernorm import RMSNorm, layer_norm_fn, rms_norm_fn
except ImportError:
    RMSNorm, layer_norm_fn, rms_norm_fn = None, None, None


class Block(nn.Module):
    def __init__(
            self, dim, mixer_cls, norm_cls=nn.LayerNorm, fused_add_norm=False, residual_in_fp32=False, drop_path=0.,
    ):
        """
        Simple block wrapping a mixer class with LayerNorm/RMSNorm and residual connection"

        This Block has a slightly different structure compared to a regular
        prenorm Transformer block.
        The standard block is: LN -> MHA/MLP -> Add.
        [Ref: https://arxiv.org/abs/2002.04745]
        Here we have: Add -> LN -> Mixer, returning both
        the hidden_states (output of the mixer) and the residual.
        This is purely for performance reasons, as we can fuse add and LayerNorm.
        The residual needs to be provided (except for the very first block).
        """
        super().__init__()
        self.residual_in_fp32 = residual_in_fp32
        self.fused_add_norm = fused_add_norm
        self.mixer = mixer_cls(dim)
        self.norm = norm_cls(dim)
        if self.fused_add_norm:
            assert RMSNorm is not None, "RMSNorm import fails"
            assert isinstance(
                self.norm, (nn.LayerNorm, RMSNorm)
            ), "Only LayerNorm and RMSNorm are supported for fused_add_norm"

    def forward(
            self, desc, inference_params=None
    ):
        r"""Pass the input through the encoder layer.

        Args:
            hidden_states: the sequence to the encoder layer (required).
            residual: hidden_states = Mixer(LN(residual))
        """
        hidden_states = self.norm(desc.to(dtype=self.norm.weight.dtype))
        if self.residual_in_fp32:
            desc = desc.to(torch.float32)
        hidden_states = self.mixer(hidden_states, inference_params=inference_params)
        return desc + hidden_states

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
        return self.mixer.allocate_inference_cache(batch_size, max_seqlen, dtype=dtype, **kwargs)


def create_block(
    d_model,
    ssm_cfg=None,
    norm_epsilon=1e-5,
    drop_path=0.,
    rms_norm=False,
    residual_in_fp32=False,
    fused_add_norm=False,
    layer_idx=None,
    device=None,
    dtype=None,
    if_bimamba=False,
    bimamba_type="none",
    if_devide_out=False,
    init_layer_scale=None,
):
    if if_bimamba:
        bimamba_type = "v1"
    if ssm_cfg is None:
        ssm_cfg = {}
    factory_kwargs = {"device": device, "dtype": dtype}
    mixer_cls = partial(Mamba, layer_idx=layer_idx, **ssm_cfg, **factory_kwargs)
    norm_cls = partial(
        nn.LayerNorm if not rms_norm else RMSNorm, eps=norm_epsilon, **factory_kwargs
    )
    block = Block(
        d_model,
        mixer_cls,
        norm_cls=norm_cls,
        fused_add_norm=fused_add_norm,
        residual_in_fp32=residual_in_fp32,
    )
    block.layer_idx = layer_idx
    return block


# https://github.com/huggingface/transformers/blob/c28d04e9e252a1a099944e325685f14d242ecdcd/src/transformers/models/gpt2/modeling_gpt2.py#L454
def _init_weights(
    module,
    n_layer,
    initializer_range=0.02,  # Now only used for embedding layer.
    rescale_prenorm_residual=True,
    n_residuals_per_layer=1,  # Change to 2 if we have MLP
):
    if isinstance(module, nn.Linear):
        if module.bias is not None:
            if not getattr(module.bias, "_no_reinit", False):
                nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, std=initializer_range)

    if rescale_prenorm_residual:
        # Reinitialize selected weights subject to the OpenAI GPT-2 Paper Scheme:
        #   > A modified initialization which accounts for the accumulation on the residual path with model depth. Scale
        #   > the weights of residual layers at initialization by a factor of 1/√N where N is the # of residual layers.
        #   >   -- GPT-2 :: https://openai.com/blog/better-language-models/
        #
        # Reference (Megatron-LM): https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/model/gpt_model.py
        for name, p in module.named_parameters():
            if name in ["out_proj.weight", "fc2.weight"]:
                # Special Scaled Initialization --> There are 2 Layer Norms per Transformer Block
                # Following Pytorch init, except scale by 1/sqrt(2 * n_layer)
                # We need to reinit p since this code could be called multiple times
                # Having just p *= scale would repeatedly scale it down
                nn.init.kaiming_uniform_(p, a=math.sqrt(5))
                with torch.no_grad():
                    p /= math.sqrt(n_residuals_per_layer * n_layer)


def scan_jego(desc0, desc1, step_size):
    desc_2w, desc_2h = torch.cat([desc0, desc1], 3), torch.cat([desc0, desc1], 2)  # [B, C, H, 2W], [B, C, 2H, W]
    _, _, org_h, org_2w = desc_2w.shape  # 16 24
    B, C, org_2h, org_w = desc_2h.shape  # 32 12

    H = org_h // step_size  # 8
    W = org_2w // step_size  # 12

    xs = desc_2w.new_empty((B, 4, C, H*W))  # [B, 4, 64, 96]

    xs[:, 0] = desc_2w[:, :, ::step_size, ::step_size].contiguous().view(B, C, -1)  # [B, 64, 96] [h/2, 2w/2]
    xs[:, 1] = desc_2h.transpose(dim0=2, dim1=3)[:, :, 1::step_size, 1::step_size].contiguous().view(B, C, -1)  # [B, 64, 96] [w/2, 2w/2]
    xs[:, 2] = desc_2w[:, :, ::step_size, 1::step_size].contiguous().view(B, C, -1).flip([2])  # [B, 64, 96] [h/2, 2w/2]
    xs[:, 3] = desc_2h.transpose(dim0=2, dim1=3)[:, :, ::step_size, 1::step_size].contiguous().view(B, C, -1).flip([2])  # [B, 64, 96] [w/2, 2w/2]

    xs = xs.view(B, 4, C, -1).transpose(2, 3)  # [B, 4, 96, 64]
    return xs, org_h, org_w


def merge_jego(ys, ori_h: int, ori_w: int, step_size=2):
    B, K, C, L = ys.shape
    H, W = math.ceil(ori_h / step_size), math.ceil(ori_w / step_size)

    new_h = H * step_size
    new_w = W * step_size

    y_2w = torch.zeros((B, C, new_h, 2*new_w), device=ys.device, dtype=ys.dtype)  # ys.new_empty((B, C, new_h, 2*new_w))
    y_2h = torch.zeros((B, C, 2*new_h, new_w), device=ys.device, dtype=ys.dtype)  # ys.new_empty((B, C, 2*new_h, new_w))

    y_2w[:, :, ::step_size, ::step_size] = ys[:, 0].reshape(B, C, H, 2*W)
    y_2h[:, :, 1::step_size, 1::step_size] = ys[:, 1].reshape(B, C, W, 2*H).transpose(dim0=2, dim1=3)
    y_2w[:, :, ::step_size, 1::step_size] = ys[:, 2].flip([2]).reshape(B, C, H, 2*W)
    y_2h[:, :, 1::step_size, ::step_size] = ys[:, 3].flip([2]).reshape(B, C, W, 2*H).transpose(dim0=2, dim1=3)

    if ori_h != new_h or ori_w != new_w:
        y_2w = y_2w[:, :, :ori_h, :ori_w].contiguous()
        y_2h = y_2h[:, :, :ori_h, :ori_w].contiguous()
    desc0_2w, desc1_2w = torch.chunk(y_2w, 2, dim=3)
    desc0_2h, desc1_2h = torch.chunk(y_2h, 2, dim=2)
    return desc0_2w+desc0_2h, desc1_2w+desc1_2h


def scan_jego_seq(desc0, desc1, step_size):
    desc_2w, desc_2h = torch.cat([desc0, desc1], 3), torch.cat([desc0, desc1], 2)
    _, _, org_h, org_2w = desc_2w.shape
    B, C, org_2h, org_w = desc_2h.shape

    H = org_h // step_size
    W = org_2w // step_size

    xs = desc_2w.new_empty((B, 4, C, H*W))

    xs[:, 0] = desc_2h[:, :, ::step_size, ::step_size].contiguous().view(B, C, -1)  # [h/2, 2w/2]
    xs[:, 1] = desc_2w.transpose(dim0=2, dim1=3)[:, :, 1::step_size, 1::step_size].contiguous().view(B, C, -1)  # [w/2, 2w/2]
    xs[:, 2] = desc_2h[:, :, ::step_size, 1::step_size].contiguous().view(B, C, -1).flip([2])  # [h/2, 2w/2]
    xs[:, 3] = desc_2w.transpose(dim0=2, dim1=3)[:, :, ::step_size, 1::step_size].contiguous().view(B, C, -1).flip([2])  # [w/2, 2w/2]

    xs = xs.view(B, 4, C, -1).transpose(2, 3)
    return xs, org_h, org_w


def merge_jego_seq(ys, ori_h: int, ori_w: int, step_size=2):
    B, K, C, L = ys.shape
    H, W = math.ceil(ori_h / step_size), math.ceil(ori_w / step_size)

    new_h = H * step_size
    new_w = W * step_size

    y_2w = torch.zeros((B, C, new_h, 2*new_w), device=ys.device, dtype=ys.dtype)  # ys.new_empty((B, C, new_h, 2*new_w))
    y_2h = torch.zeros((B, C, 2*new_h, new_w), device=ys.device, dtype=ys.dtype)  # ys.new_empty((B, C, 2*new_h, new_w))

    y_2h[:, :, ::step_size, ::step_size] = ys[:, 0].reshape(B, C, 2*H, W)
    y_2w[:, :, 1::step_size, 1::step_size] = ys[:, 1].reshape(B, C, 2*W, H).transpose(dim0=2, dim1=3)
    y_2h[:, :, ::step_size, 1::step_size] = ys[:, 2].flip([2]).reshape(B, C, 2*H, W)
    y_2w[:, :, 1::step_size, ::step_size] = ys[:, 3].flip([2]).reshape(B, C, 2*W, H).transpose(dim0=2, dim1=3)

    if ori_h != new_h or ori_w != new_w:
        y_2w = y_2w[:, :, :ori_h, :ori_w].contiguous()
        y_2h = y_2h[:, :, :ori_h, :ori_w].contiguous()
    desc0_2w, desc1_2w = torch.chunk(y_2w, 2, dim=3)
    desc0_2h, desc1_2h = torch.chunk(y_2h, 2, dim=2)
    return desc0_2w+desc0_2h, desc1_2w+desc1_2h


def scan_vim(desc0, desc1):
    B, C, org_h, org_w = desc0.shape
    desc_2w = torch.cat([desc0, desc1], 3)

    H = org_h
    W = desc_2w.shape[3]

    xs = desc_2w.new_empty((B, 2, C, H*W))

    xs[:, 0] = desc_2w.view(B, C, -1)  # [h/2, 2w/2]
    xs[:, 1] = desc_2w.view(B, C, -1).flip([2])  # [w/2, 2w/2]

    xs = xs.view(B, 2, C, -1).transpose(2, 3)
    return xs, org_h, org_w


def merge_vim(ys, org_h, org_w):
    B, K, C, L = ys.shape

    y_2w_f = ys[:, 0].reshape(B, C, org_h, 2*org_w)
    y_2w_b = ys[:, 1].flip([2]).reshape(B, C, org_h, 2*org_w)
    y_2w = y_2w_f + y_2w_b
    desc0, desc1 = torch.chunk(y_2w, 2, dim=3)
    return desc0, desc1


def scan_vmamba(desc0, desc1):
    B, C, org_h, org_w = desc0.shape
    desc_2w = torch.cat([desc0, desc1], 3)
    desc_2h = torch.cat([desc0, desc1], 2)

    H = org_h
    W = desc_2w.shape[3]

    xs = desc_2w.new_empty((B, 4, C, H*W))

    xs[:, 0] = desc_2w.view(B, C, -1)  # [h/2, 2w/2]
    xs[:, 1] = desc_2w.view(B, C, -1).flip([2])  # [w/2, 2w/2]
    xs[:, 2] = desc_2h.transpose(dim0=2, dim1=3).contiguous().view(B, C, -1)  # [h/2, 2w/2]
    xs[:, 3] = desc_2h.transpose(dim0=2, dim1=3).contiguous().view(B, C, -1).flip([2])  # [w/2, 2w/2]

    xs = xs.view(B, 4, C, -1).transpose(2, 3)
    return xs, org_h, org_w


def merge_vmamba(ys, org_h, org_w):
    B, K, C, L = ys.shape

    y_2w_f = ys[:, 0].reshape(B, C, org_h, 2*org_w)
    y_2w_b = ys[:, 1].flip([2]).reshape(B, C, org_h, 2*org_w)
    y_2h_f = ys[:, 2].reshape(B, C, org_w, 2*org_h).transpose(2, 3)
    y_2h_b = ys[:, 3].flip([2]).reshape(B, C, org_w, 2*org_h).transpose(2, 3)
    y_2w, y_2h = y_2w_f + y_2w_b, y_2h_f + y_2h_b
    desc0_w, desc1_w = torch.chunk(y_2w, 2, dim=3)
    desc0_h, desc1_h = torch.chunk(y_2h, 2, dim=2)
    return desc0_w+desc0_h, desc1_w+desc1_h


def scan_evmamba(desc0, desc1, step_size):
    desc_2w, desc_2h = torch.cat([desc0, desc1], 3), torch.cat([desc0, desc1], 2)
    _, _, org_h, org_2w = desc_2w.shape
    B, C, org_2h, org_w = desc_2h.shape

    H = org_h // step_size
    W = org_2w // step_size

    xs = desc_2w.new_empty((B, 4, C, H*W))

    xs[:, 0] = desc_2w[:, :, ::step_size, ::step_size].contiguous().view(B, C, -1)  # [h/2, 2w/2]
    xs[:, 1] = desc_2h.transpose(dim0=2, dim1=3)[:, :, 1::step_size, 1::step_size].contiguous().view(B, C, -1)  # [w/2, 2w/2]
    xs[:, 2] = desc_2w[:, :, ::step_size, 1::step_size].contiguous().view(B, C, -1)  # [h/2, 2w/2]
    xs[:, 3] = desc_2h.transpose(dim0=2, dim1=3)[:, :, ::step_size, 1::step_size].contiguous().view(B, C, -1)  # [w/2, 2w/2]

    xs = xs.view(B, 4, C, -1).transpose(2, 3)
    return xs, org_h, org_w


def merge_evmamba(ys, ori_h: int, ori_w: int, step_size=2):
    B, K, C, L = ys.shape
    H, W = math.ceil(ori_h / step_size), math.ceil(ori_w / step_size)

    new_h = H * step_size
    new_w = W * step_size

    y_2w = torch.zeros((B, C, new_h, 2*new_w), device=ys.device, dtype=ys.dtype)  # ys.new_empty((B, C, new_h, 2*new_w))
    y_2h = torch.zeros((B, C, 2*new_h, new_w), device=ys.device, dtype=ys.dtype)  # ys.new_empty((B, C, 2*new_h, new_w))

    y_2w[:, :, ::step_size, ::step_size] = ys[:, 0].reshape(B, C, H, 2*W)
    y_2h[:, :, 1::step_size, 1::step_size] = ys[:, 1].reshape(B, C, W, 2*H).transpose(dim0=2, dim1=3)
    y_2w[:, :, ::step_size, 1::step_size] = ys[:, 2].reshape(B, C, H, 2*W)
    y_2h[:, :, 1::step_size, ::step_size] = ys[:, 3].reshape(B, C, W, 2*H).transpose(dim0=2, dim1=3)

    if ori_h != new_h or ori_w != new_w:
        y_2w = y_2w[:, :, :ori_h, :ori_w].contiguous()
        y_2h = y_2h[:, :, :ori_h, :ori_w].contiguous()
    desc0_2w, desc1_2w = torch.chunk(y_2w, 2, dim=3)
    desc0_2h, desc1_2h = torch.chunk(y_2h, 2, dim=2)
    return desc0_2w+desc0_2h, desc1_2w+desc1_2h


class JointMamba(nn.Module):
    def __init__(self, feature_dim: int, depth,
                 ssm_cfg=None,
                 norm_epsilon: float = 1e-5,
                 rms_norm: bool = False,
                 initializer_cfg=None,
                 fused_add_norm=False,
                 residual_in_fp32=False,
                 if_bimamba=False,
                 bimamba_type="none",
                 if_devide_out=False,
                 init_layer_scale=None,):
        super().__init__()
        self.residual_in_fp32 = residual_in_fp32
        self.fused_add_norm = fused_add_norm
        self.num_layers = depth
        self.layers = nn.ModuleList()
        for i in range(depth):
            self.layers.append(create_block(
                    feature_dim,
                    ssm_cfg=ssm_cfg,
                    norm_epsilon=norm_epsilon,
                    rms_norm=rms_norm,
                    residual_in_fp32=residual_in_fp32,
                    fused_add_norm=fused_add_norm,
                    layer_idx=i,
                    if_bimamba=if_bimamba,
                    bimamba_type=bimamba_type,
                    if_devide_out=if_devide_out,
                    init_layer_scale=init_layer_scale,
                ))
        # mamba init
        self.apply(
            partial(
                _init_weights,
                n_layer=depth,
                **(initializer_cfg if initializer_cfg is not None else {}),
            )
        )
        self.aggregator = GLU_3(feature_dim, feature_dim)

    def forward(self, data):
        desc0, desc1 = data['feat_8_0'], data['feat_8_1']
        desc0, desc1 = desc0.view(data['bs'], -1, data['h_8'], data['w_8']), desc1.view(data['bs'], -1, data['h_8'], data['w_8'])  # [B, 64, 16, 12]
        x, ori_h, ori_w = scan_jego(desc0, desc1, 2)
        for i in range(len(self.layers) // 4):
            y0 = self.layers[i * 4](x[:, 0])
            y1 = self.layers[i * 4 + 1](x[:, 1])
            y2 = self.layers[i * 4 + 2](x[:, 2])
            y3 = self.layers[i * 4 + 3](x[:, 3])
            y = torch.stack([y0, y1, y2, y3], 1).transpose(2, 3)
            x = y  # update x for next layer group
        desc0, desc1 = merge_jego(x, ori_h, ori_w, 2)
        desc = self.aggregator(torch.cat([desc0, desc1], 0))
        desc0, desc1 = torch.chunk(desc, 2, dim=0)
        desc0, desc1 = desc0.flatten(2, 3), desc1.flatten(2, 3)
        data.update({
            'feat_8_0': desc0,
            'feat_8_1': desc1,
        })
        return data


# =============================================================================
# PointMambaScan-style helpers for JointMambaPC_v2
# =============================================================================

def serialization(pos, feat=None, x_res=None, order="z", layers_outputs=None, grid_size=0.02):
    """Hilbert/z-order serialize a batch of point clouds.

    Reorders all point attributes according to the specified space-filling curve
    so that spatial neighbors become sequence neighbors.

    Args:
        pos: (B, N, 3) point coordinates
        feat: (B, N, C) optional features
        x_res: (B, N, C) optional auxiliary features (e.g. positional embeddings)
        order: serialization mode, e.g. 'hilbert', 'hilbert-trans', 'z'
        layers_outputs: list of tensors to reorder alongside
        grid_size: grid cell size for coordinate discretization

    Returns:
        pos, order, inverse_order, feat, x_res — all reordered
    """
    if layers_outputs is None:
        layers_outputs = []
    bs, n_p, _ = pos.size()
    if not isinstance(order, list):
        order = [order]

    scaled_coord = pos / grid_size
    grid_coord = torch.floor(scaled_coord).to(torch.int64)
    min_coord = grid_coord.min(dim=1, keepdim=True)[0]
    grid_coord = grid_coord - min_coord

    batch_idx = (torch.arange(0, pos.shape[0], 1.0)
                 .unsqueeze(1).repeat(1, pos.shape[1])
                 .to(torch.int64).to(pos.device))

    point_dict = {'batch': batch_idx.flatten(), 'grid_coord': grid_coord.flatten(0, 1)}
    point_dict = Point(**point_dict)
    point_dict.serialization(order=order)

    order_idx = point_dict.serialized_order
    inverse_order = point_dict.serialized_inverse

    pos = pos.flatten(0, 1)[order_idx].reshape(bs, n_p, -1).contiguous()
    if feat is not None:
        feat = feat.flatten(0, 1)[order_idx].reshape(bs, n_p, -1).contiguous()
    if x_res is not None:
        x_res = x_res.flatten(0, 1)[order_idx].reshape(bs, n_p, -1).contiguous()

    for i in range(len(layers_outputs)):
        layers_outputs[i] = layers_outputs[i].flatten(0, 1)[order_idx].reshape(bs, n_p, -1).contiguous()
    return pos, order_idx, inverse_order, feat, x_res


def serialization_func(p, x, x_res, order, layers_outputs=None, grid_size=0.02):
    if layers_outputs is None:
        layers_outputs = []
    p, order_idx, inverse_order, x, x_res = serialization(
        p, x, x_res=x_res, order=order, layers_outputs=layers_outputs, grid_size=grid_size)
    return p, order_idx, inverse_order, x, x_res


def init_OrderScale(dim):
    gamma = nn.Parameter(torch.ones(dim))
    beta = nn.Parameter(torch.zeros(dim))
    nn.init.normal_(gamma, mean=1, std=.02)
    nn.init.normal_(beta, std=.02)
    return gamma, beta


def apply_OrderScale(x, gamma, beta):
    assert gamma.shape == beta.shape
    if x.shape[-1] == gamma.shape[0]:
        return x * gamma + beta
    elif x.shape[1] == gamma.shape[0]:
        return x * gamma.view(1, -1, 1, 1) + beta.view(1, -1, 1, 1)
    else:
        raise ValueError('the input tensor shape does not match the shape of the scale factor.')


def create_scan_block(
        d_model,
        ssm_cfg=None,
        norm_epsilon=1e-5,
        rms_norm=False,
        residual_in_fp32=False,
        fused_add_norm=False,
        layer_idx=None,
        drop_path=0.,
        device=None,
        dtype=None,
):
    if ssm_cfg is None:
        ssm_cfg = {}
    factory_kwargs = {"device": device, "dtype": dtype}
    mixer_cls = partial(Mamba, layer_idx=layer_idx, **ssm_cfg, **factory_kwargs)
    norm_cls = partial(
        nn.LayerNorm if not rms_norm else RMSNorm, eps=norm_epsilon, **factory_kwargs
    )
    block = ScanBlock(
        d_model,
        mixer_cls,
        norm_cls=norm_cls,
        fused_add_norm=fused_add_norm,
        residual_in_fp32=residual_in_fp32,
        drop_path=drop_path,
    )
    block.layer_idx = layer_idx
    return block


class MixerModel(nn.Module):
    """Sequential stack of Mamba blocks, aligned with PointMambaScan's MixerModel."""

    def __init__(
            self,
            d_model: int,
            n_layer: int,
            ssm_cfg=None,
            norm_epsilon: float = 1e-5,
            rms_norm: bool = False,
            initializer_cfg=None,
            fused_add_norm=False,
            residual_in_fp32=False,
            drop_out: int = 0.,
            drop_path=0.,
            device=None,
            dtype=None,
    ) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.residual_in_fp32 = residual_in_fp32
        self.fused_add_norm = fused_add_norm
        if self.fused_add_norm:
            if layer_norm_fn is None or rms_norm_fn is None:
                raise ImportError("Failed to import Triton LayerNorm / RMSNorm kernels")

        self.layers = nn.ModuleList(
            [
                create_scan_block(
                    d_model,
                    ssm_cfg=ssm_cfg,
                    norm_epsilon=norm_epsilon,
                    rms_norm=rms_norm,
                    residual_in_fp32=residual_in_fp32,
                    fused_add_norm=fused_add_norm,
                    layer_idx=i,
                    drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                    **factory_kwargs,
                )
                for i in range(n_layer)
            ]
        )

        self.norm_f = (nn.LayerNorm if not rms_norm else RMSNorm)(
            d_model, eps=norm_epsilon, **factory_kwargs
        )

        self.apply(
            partial(
                _init_weights,
                n_layer=n_layer,
                **(initializer_cfg if initializer_cfg is not None else {}),
            )
        )
        self.drop_out = nn.Dropout(drop_out) if drop_out > 0. else nn.Identity()

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
        return {
            i: layer.allocate_inference_cache(batch_size, max_seqlen, dtype=dtype, **kwargs)
            for i, layer in enumerate(self.layers)
        }

    def forward(self, input_ids, pos, inference_params=None):
        hidden_states = input_ids + pos
        for layer in self.layers:
            hidden_states = layer(
                hidden_states, inference_params=inference_params
            )
            hidden_states = self.drop_out(hidden_states)
        hidden_states = self.norm_f(hidden_states.to(dtype=self.norm_f.weight.dtype))
        return hidden_states


class JointMambaPC_v2(nn.Module):
    """Joint Mamba for 3D Point Clouds with Hilbert Serialization.

    Extends JamMa's Joint Mamba from 2D image grids to irregular 3D point clouds
    by using Hilbert curve serialization (from PointMamba) to create ordered 1D
    sequences that preserve spatial locality. Bidirectional Hilbert orderings
    (hilbert + hilbert-trans) provide diverse interleaving patterns, analogous to
    JeGo's 4-directional scan on 2D grids.

    Key design (aligned with PointMambaScan):
    1. Concatenate ref+src into a joint point cloud
    2. Hilbert-serialize with bidirectional ordering ('hilbert' + 'hilbert-trans')
    3. Apply learnable OrderScale per direction
    4. Concatenate forward+backward sequences → MixerModel with block_scan.Block
    5. Split, unsort, aggregate across directions → GLU fusion

    Args:
        config: configuration object with attributes:
            trans_dim: feature dimension (C)
            depth: number of Mamba blocks
            rms_norm: use RMSNorm instead of LayerNorm
            drop_out: dropout rate after each block
            drop_path: stochastic depth rate
    """

    def __init__(self, config, **kwargs):
        super().__init__()
        self.config = config

        self.trans_dim = config.trans_dim
        self.depth = config.depth

        self.rms_norm = getattr(config, 'rms_norm', False)
        self.drop_out = getattr(config, 'drop_out', 0.)
        drop_path = getattr(config, 'drop_path', 0.)

        dpr = [x.item() for x in torch.linspace(0, drop_path, self.depth)]

        self.blocks = MixerModel(
            d_model=self.trans_dim,
            n_layer=self.depth,
            rms_norm=self.rms_norm,
            drop_out=self.drop_out,
            drop_path=dpr,
        )

        self.OrderScale_gamma_1, self.OrderScale_beta_1 = init_OrderScale(self.trans_dim)
        self.OrderScale_gamma_2, self.OrderScale_beta_2 = init_OrderScale(self.trans_dim)

        self.aggregator_ref = GLU(self.trans_dim, self.trans_dim)
        self.aggregator_src = GLU(self.trans_dim, self.trans_dim)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv1d):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def _get_grid_size(self, ref_points, src_points):
        """Auto-compute grid_size from point cloud extent, same as v1 JointMambaPC."""
        all_points = torch.cat([ref_points, src_points], dim=1)  # (B, N+M, 3)
        extent = (all_points.amax(dim=1) - all_points.amin(dim=1)).max()
        return (extent / 100.0).clamp(min=1e-6).item()

    def forward(
        self,
        ref_feats,
        src_feats,
        ref_points,
        src_points,
        ref_embeddings=None,
        src_embeddings=None,
    ):
        """Forward pass with bidirectional Hilbert joint scanning.

        Args:
            ref_feats: (B, N, C) reference point features
            src_feats: (B, M, C) source point features
            ref_points: (B, N, 3) reference point coordinates
            src_points: (B, M, 3) source point coordinates
            ref_embeddings: (B, N, C) optional per-point GSE embeddings
            src_embeddings: (B, M, C) optional per-point GSE embeddings

        Returns:
            ref_out: (B, N, trans_dim) updated reference features
            src_out: (B, M, trans_dim) updated source features
        """
        B, N, _ = ref_feats.shape
        M = src_feats.shape[1]

        # 1. Add per-point GSE embeddings if provided
        if ref_embeddings is not None:
            ref_feats = ref_feats + ref_embeddings
        if src_embeddings is not None:
            src_feats = src_feats + src_embeddings

        # 2. Auto-compute grid size from point cloud extent (aligned with v1)
        grid_size = self._get_grid_size(ref_points, src_points)

        # 3. Concatenate into a joint point cloud
        joint_points = torch.cat([ref_points, src_points], dim=1)  # [B, N+M, 3]
        joint_feats = torch.cat([ref_feats, src_feats], dim=1)     # [B, N+M, C]

        # 4. Bidirectional Hilbert serialization
        #    NOTE: no pos_embed; GSE embeddings already provide geometric information,
        #    aligned with v1 JointMambaPC which uses only GSE without extra pos encoding.
        _, order_fwd, inv_fwd, joint_feats_fwd, _ = serialization_func(
            joint_points, joint_feats, None, 'hilbert', grid_size=grid_size)
        _, order_bwd, inv_bwd, joint_feats_bwd, _ = serialization_func(
            joint_points, joint_feats, None, 'hilbert-trans', grid_size=grid_size)

        # 5. Apply OrderScale per direction
        joint_feats_fwd = apply_OrderScale(
            joint_feats_fwd, self.OrderScale_gamma_1, self.OrderScale_beta_1)
        joint_feats_bwd = apply_OrderScale(
            joint_feats_bwd, self.OrderScale_gamma_2, self.OrderScale_beta_2)

        # 4. Concatenate forward + backward sequences
        x = torch.cat([joint_feats_fwd, joint_feats_bwd], dim=1)  # [B, 2*(N+M), C]

        # 5. MixerModel: pass zeros as pos (no extra position encoding;
        #    GSE+backbone features carry all geometric info, aligned with v1)
        x = self.blocks(x, torch.zeros_like(x))

        # 6. Split forward/backward
        L = N + M
        x_fwd = x[:, :L, :]     # [B, N+M, trans_dim]
        x_bwd = x[:, L:, :]     # [B, N+M, trans_dim]

        # 7. Unsort each direction back to original point order
        # inverse_order maps: original_position → sorted_position
        x_fwd = x_fwd.flatten(0, 1)[inv_fwd[0]].reshape(B, L, -1).contiguous()
        x_bwd = x_bwd.flatten(0, 1)[inv_bwd[0]].reshape(B, L, -1).contiguous()

        # 8. Aggregate across directions (average)
        x_joint = (x_fwd + x_bwd) / 2.0  # [B, N+M, trans_dim]

        # 9. Split into ref and src
        ref_out = x_joint[:, :N, :]  # [B, N, trans_dim]
        src_out = x_joint[:, N:, :]  # [B, M, trans_dim]

        # 10. Per-point GLU aggregation for feature refinement
        ref_out = self.aggregator_ref(ref_out)
        src_out = self.aggregator_src(src_out)

        return ref_out, src_out


if __name__ == '__main__':
    import os
    from pathlib import Path

    this_file = Path(__file__).resolve()
    repo_root = this_file.parents[3]

    print(f"[joint_mamba test] __file__ = {this_file}")
    print(f"[joint_mamba test] repo_root = {repo_root}")

    if not this_file.exists():
        raise FileNotFoundError(f"找不到当前脚本文件：{this_file}")
    if not repo_root.exists():
        raise FileNotFoundError(f"找不到推断的仓库根目录：{repo_root}")

    torch.manual_seed(0)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[joint_mamba test] device = {device}")

    # ========== Test 1: JointMamba ==========
    print("\n=== Test 1: JointMamba ===")
    bs = 2
    feature_dim = 64
    h_8, w_8 = 16, 12
    depth = 4

    model = JointMamba(feature_dim=feature_dim, depth=depth).to(device)
    model.eval()

    L = h_8 * w_8
    feat_8_0 = torch.randn(bs, feature_dim, L, device=device)
    feat_8_1 = torch.randn(bs, feature_dim, L, device=device)

    data = {'bs': bs, 'h_8': h_8, 'w_8': w_8,
            'feat_8_0': feat_8_0, 'feat_8_1': feat_8_1}

    with torch.no_grad():
        out = model(data)

    out0, out1 = out['feat_8_0'], out['feat_8_1']
    assert tuple(out0.shape) == (bs, feature_dim, L), f"shape mismatch: {out0.shape}"
    assert tuple(out1.shape) == (bs, feature_dim, L), f"shape mismatch: {out1.shape}"
    assert torch.isfinite(out0).all() and torch.isfinite(out1).all(), "NaN/Inf in output"
    print("[JointMamba test] OK")

    # ========== Test 2: JointMambaPC_v2 ==========
    print("\n=== Test 2: JointMambaPC_v2 ===")

    class TestConfig:
        trans_dim = 128
        depth = 4
        drop_out = 0.
        drop_path = 0.
        rms_norm = False

    cfg = TestConfig()

    model_pc = JointMambaPC_v2(cfg).to(device)
    model_pc.eval()

    B, N, M = 2, 32, 28
    ref_feats = torch.randn(B, N, cfg.trans_dim, device=device)
    src_feats = torch.randn(B, M, cfg.trans_dim, device=device)
    ref_points = torch.randn(B, N, 3, device=device)
    src_points = torch.randn(B, M, 3, device=device)
    ref_emb = torch.randn(B, N, cfg.trans_dim, device=device)
    src_emb = torch.randn(B, M, cfg.trans_dim, device=device)

    with torch.no_grad():
        ref_out, src_out = model_pc(ref_feats, src_feats, ref_points, src_points,
                                     ref_embeddings=ref_emb, src_embeddings=src_emb)

    print(f"ref_out.shape = {tuple(ref_out.shape)}")
    print(f"src_out.shape = {tuple(src_out.shape)}")
    assert tuple(ref_out.shape) == (B, N, cfg.trans_dim), f"shape mismatch: {ref_out.shape}"
    assert tuple(src_out.shape) == (B, M, cfg.trans_dim), f"shape mismatch: {src_out.shape}"
    assert torch.isfinite(ref_out).all() and torch.isfinite(src_out).all(), "NaN/Inf in output"
    print("[JointMambaPC_v2 test] OK")

    # ========== Test 3: JointMambaPC_v2 backward ==========
    print("\n=== Test 3: JointMambaPC_v2 backward ===")
    model_pc.train()
    ref_out, src_out = model_pc(ref_feats, src_feats, ref_points, src_points,
                                 ref_embeddings=ref_emb, src_embeddings=src_emb)
    loss = ref_out.sum() + src_out.sum()
    loss.backward()
    print(f"loss = {loss.item():.4f}")
    for name, p in model_pc.named_parameters():
        if p.grad is None and p.requires_grad:
            print(f"  WARNING: {name} has no grad")
    print("[JointMambaPC_v2 backward] OK")

    print("\n[all tests] OK")
