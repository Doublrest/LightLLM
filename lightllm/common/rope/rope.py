"""RoPE 算子实现与表缓存。

模型层在加载期通过 get_rope() 获取本层的 Rope / MRope / MultiAxisRope 实例：
- 静态配置由 RopeConfig 承载，表数学由 RopeScaling 在 CPU fp32 计算后搬到目标设备。
- 相同 (table_key, dtype, device) 的 cos/sin 表在 Rope._table_cache 内跨层、跨主/草稿模型共享，
  包括 dtype=torch.complex64 时零拷贝共享 freqs_cis 的 .real/.imag 视图。
- 前向通过 forward()（及 __call__）原地旋转 q/k，kernel 内部直接按 position_ids 查表。
"""

from __future__ import annotations

from typing import Any, ClassVar, Mapping, Optional, Sequence, Type

import torch

from .config import RopeConfig
from .scaling import build_cos_sin


class Rope:
    """标准 1D RoPE 算子，支持 NeoX 与 GPT-J 两种旋转布局以及局部旋转。"""

    # 按 (config.table_key(), dtype, device) 缓存预计算表，使同配置层与主/草稿模型共享显存。
    _table_cache: ClassVar[dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]]] = {}

    # --- 构造函数 ---
    def __init__(
        self,
        config: RopeConfig,
        cos_cached: torch.Tensor,
        sin_cached: torch.Tensor,
        freqs_cis: Optional[torch.Tensor] = None,
    ) -> None:
        # 当前层的静态 RoPE 配置。
        self.config = config
        # 预计算余弦表，形状 [max_position, rotary_dim // 2]（ntk_alpha_set / longrope 为多段拼接）。
        self.cos_cached = cos_cached
        # 预计算正弦表，形状与 cos_cached 一致。
        self.sin_cached = sin_cached
        # complex64 复数表，形状 [max_position, rotary_dim // 2]；按需惰性构造或直接来自 complex64 建表。
        self._freqs_cis = freqs_cis

    @staticmethod
    def _normalize_device(device: str | torch.device) -> torch.device:
        dev = torch.device(device)
        if dev.type == "cuda" and dev.index is None:
            return torch.device("cuda", torch.cuda.current_device())
        return dev

    # --- 建表与缓存 ---
    @classmethod
    def build(cls, config: RopeConfig, dtype: torch.dtype, device: str | torch.device = "cuda") -> Rope:
        """按 config 新建一份 cos/sin 表并构造算子实例，不读写共享表缓存。"""
        dev = cls._normalize_device(device)
        cos, sin = build_cos_sin(config)
        if dtype == torch.complex64:
            freqs_cis = torch.complex(cos.to(device=dev), sin.to(device=dev))
            return cls(config, freqs_cis.real, freqs_cis.imag, freqs_cis=freqs_cis)
        return cls(config, cos.to(device=dev, dtype=dtype), sin.to(device=dev, dtype=dtype))

    @classmethod
    def from_cache(cls, config: RopeConfig, dtype: torch.dtype, device: str | torch.device = "cuda") -> Rope:
        """从共享表缓存复用（或首次构造）cos/sin 表，返回绑定该表的算子实例。"""
        dev = cls._normalize_device(device)
        key = (config.table_key(), dtype, str(dev))
        cached = Rope._table_cache.get(key)
        if cached is None:
            rope = cls.build(config, dtype=dtype, device=dev)
            Rope._table_cache[key] = (rope.cos_cached, rope.sin_cached, rope._freqs_cis)
            return rope
        cos, sin, freqs_cis = cached
        return cls(config, cos, sin, freqs_cis=freqs_cis)

    @classmethod
    def clear_cache(cls) -> None:
        """清空共享表缓存。"""
        Rope._table_cache.clear()

    @property
    def freqs_cis(self) -> torch.Tensor:
        """complex64 复数视图，供 DeepSeek-V4 等自定义融合 CUDA kernel 消费。"""
        if self._freqs_cis is None:
            self._freqs_cis = torch.complex(self.cos_cached.float(), self.sin_cached.float())
        return self._freqs_cis

    # --- 前向计算 ---
    def forward(self, positions: torch.Tensor, q: torch.Tensor, k: Optional[torch.Tensor] = None) -> None:
        """按 positions（形状 [T]）原地旋转 q（形状 [T, Hq, D]）和可选 k（形状 [T, Hk, D]）。"""
        from .kernels.rope import rope_fwd

        cos = self.cos_cached if self.cos_cached.stride(1) == 1 else self.cos_cached.contiguous()
        sin = self.sin_cached if self.sin_cached.stride(1) == 1 else self.sin_cached.contiguous()
        rope_fwd(q, k, cos, sin, positions, self.config.rotary_dim, self.config.is_neox_style)

    def __call__(self, positions: torch.Tensor, q: torch.Tensor, k: Optional[torch.Tensor] = None) -> None:
        return self.forward(positions, q, k)


class MRope(Rope):
    """多模态 3 轴 MRoPE 算子（Qwen2-VL / Qwen3-VL / Qwen3.5 / Qwen4-MoE）。"""

    def __init__(
        self,
        config: RopeConfig,
        cos_cached: torch.Tensor,
        sin_cached: torch.Tensor,
        freqs_cis: Optional[torch.Tensor] = None,
    ) -> None:
        section = config.mrope_section
        if section is None or len(section) != 3 or any(s < 0 for s in section):
            raise ValueError(f"MRope requires a 3-element non-negative mrope_section, got {section}")
        if not config.is_neox_style:
            raise ValueError("MRope only supports NeoX layout")
        Rope.__init__(self, config, cos_cached, sin_cached, freqs_cis=freqs_cis)

    def forward(self, positions: torch.Tensor, q: torch.Tensor, k: torch.Tensor) -> None:
        """按 3 轴 positions（形状 [3, T]）原地旋转 q 与 k。"""
        from .kernels.mrope import mrope_fwd

        mrope_fwd(
            q,
            k,
            self.cos_cached,
            self.sin_cached,
            positions,
            self.config.rotary_dim,
            self.config.mrope_section,
            self.config.mrope_interleaved,
        )

    def gather_cos_sin(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """按 1D [T] 或 3 轴 [3, T] positions 合并查表，返回 [T, rotary_dim // 2] 的 cos/sin。"""
        from .kernels.mrope import gather_mrope_cos_sin

        return gather_mrope_cos_sin(
            self.cos_cached,
            self.sin_cached,
            positions,
            self.config.mrope_section,
            self.config.mrope_interleaved,
        )


class MultiAxisRope:
    """多轴独立子空间拼接 RoPE（如 Neo 的时间 + 空间两轴组合）。"""

    def __init__(self, axes: Sequence[Rope]) -> None:
        # 按通道顺序拼接的子 RoPE 列表，第 i 项消费 positions[i]。
        self.axes = tuple(axes)
        # 所有子轴覆盖的头维度总和。
        self.head_dim = sum(rope.config.head_dim for rope in self.axes)

    def forward(self, positions: torch.Tensor, q: torch.Tensor, k: Optional[torch.Tensor] = None) -> None:
        """逐轴切分 head_dim 并原地旋转对应的子通道。"""
        start = 0
        for axis, rope in enumerate(self.axes):
            end = start + rope.config.head_dim
            rope.forward(positions[axis], q[..., start:end], None if k is None else k[..., start:end])
            start = end

    def __call__(self, positions: torch.Tensor, q: torch.Tensor, k: Optional[torch.Tensor] = None) -> None:
        return self.forward(positions, q, k)


def get_rope(
    config: Mapping[str, Any],
    head_dim: int,
    max_position: int,
    dtype: torch.dtype,
    device: str | torch.device = "cuda",
    rope_cls: Type[Rope] = Rope,
    layer_type: Optional[str] = None,
    ntk_alpha: Optional[float] = None,
    is_neox_style: bool = True,
    mrope_interleaved: Optional[bool] = None,
    default_mrope_section: Optional[tuple[int, ...]] = None,
) -> Rope:
    """从 HF model config 构造（并复用共享表缓存）一层使用的 RoPE 算子实例。"""
    if ntk_alpha is None:
        from lightllm.utils.envs_utils import get_rope_ntk_alpha

        ntk_alpha = get_rope_ntk_alpha()
    rope_cfg = RopeConfig.from_hf_config(
        config,
        head_dim=head_dim,
        max_position=max_position,
        layer_type=layer_type,
        ntk_alpha=ntk_alpha,
        is_neox_style=is_neox_style,
        mrope_interleaved=mrope_interleaved,
        default_mrope_section=default_mrope_section,
    )
    return rope_cls.from_cache(rope_cfg, dtype=dtype, device=device)
