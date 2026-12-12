"""单层 RoPE 的加载期静态配置与 HuggingFace 配置解析。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Optional


@dataclass(frozen=True)
class RopeConfig:
    """单层 RoPE 的静态配置，在模型加载时确定并由 Rope 实例持有。"""

    # 单个注意力头的完整维度，用于校验 rotary_dim 上界及 proportional RoPE 频率计算。
    head_dim: int
    # 实际参与旋转的前部偶数通道数，满足 0 < rotary_dim <= head_dim；超出部分保持原样。
    rotary_dim: int
    # RoPE 频率底数（theta），已包含默认/线性路径上的 NTK alpha 底数缩放结果。
    base: float
    # 预计算 cos/sin 表的最大位置行数，决定查表有效范围 [0, max_position)。
    max_position: int
    # 长度外推缩放策略名：default、linear、proportional、dynamic、yarn、llama3、longrope、ntk_alpha_set。
    scaling_type: str = "default"
    # 长度外推缩放系数（factor），由各缩放策略在建表时消费。
    scaling_factor: float = 1.0
    # 缩放策略专属参数字典（如 yarn 的 beta_fast/mscale、longrope 的 short/long_factor 等）。
    scaling_params: dict[str, Any] = field(default_factory=dict)
    # 为真时按 NeoX 半切布局旋转 (i, i + rotary_dim/2)；为假时按 GPT-J 相邻对布局旋转 (2i, 2i + 1)。
    is_neox_style: bool = True
    # 多模态 MRoPE 的三轴非负频率分段 (t, h, w)，超出部分归时间轴；普通 1D RoPE 为 None。
    mrope_section: Optional[tuple[int, ...]] = None
    # 为真时采用交错排布的 MRoPE（Qwen3-VL / Qwen3.5 / Qwen4-MoE），否则按三段连续排布（Qwen2-VL）。
    mrope_interleaved: bool = False

    def __post_init__(self) -> None:
        if self.head_dim <= 0:
            raise ValueError(f"head_dim must be positive, got {self.head_dim}")
        if self.rotary_dim <= 0 or self.rotary_dim % 2 != 0 or self.rotary_dim > self.head_dim:
            raise ValueError(f"rotary_dim must be even and in (0, {self.head_dim}], got {self.rotary_dim}")
        if self.base <= 0:
            raise ValueError(f"base must be positive, got {self.base}")
        if self.max_position <= 0:
            raise ValueError(f"max_position must be positive, got {self.max_position}")
        if self.scaling_factor <= 0:
            raise ValueError(f"scaling_factor must be positive, got {self.scaling_factor}")

    @classmethod
    def from_hf_config(
        cls,
        config: Mapping[str, Any],
        head_dim: int,
        max_position: int,
        layer_type: Optional[str] = None,
        ntk_alpha: float = 1.0,
        is_neox_style: bool = True,
        mrope_interleaved: Optional[bool] = None,
        default_mrope_section: Optional[tuple[int, ...]] = None,
    ) -> RopeConfig:
        """从 HuggingFace model config 解析出当前层的静态 RopeConfig。"""
        params = cls._extract_rope_params(config, layer_type)

        if config.get("use_dynamic_ntk", False) and config.get("use_logn_attn", False):
            scaling_type = "ntk_alpha_set"
        else:
            scaling_type = params.get("rope_type") or params.get("type") or "default"
            if scaling_type == "su":
                scaling_type = "longrope"
            elif scaling_type == "mrope":
                scaling_type = "default"

        base = float(params.get("rope_theta") or config.get("rope_theta") or config.get("rotary_emb_base") or 10000.0)

        raw_partial = params.get("partial_rotary_factor")
        if raw_partial is None:
            raw_partial = config.get("partial_rotary_factor")
        partial = float(1.0 if raw_partial is None else raw_partial)
        rotary_dim = head_dim if scaling_type == "proportional" else int(partial * head_dim)
        default_factor = 8.0 if scaling_type == "llama3" else 1.0
        raw_factor = params.get("factor")
        scaling_factor = float(default_factor if raw_factor is None else raw_factor)

        if scaling_type in ("default", "linear") and ntk_alpha > 1:
            base = base * (ntk_alpha ** (rotary_dim / (rotary_dim - 2)))

        scaling_params: dict[str, Any] = {}
        original_max_pos = (
            config.get("original_max_position_embeddings")
            or params.get("original_max_position_embeddings")
            or config.get("max_position_embeddings")
        )

        if scaling_type == "yarn":
            for k in ("beta_fast", "beta_slow", "mscale", "mscale_all_dim", "attention_factor", "truncate"):
                if k in params:
                    scaling_params[k] = params[k]
            if original_max_pos is not None:
                scaling_params["original_max_position_embeddings"] = int(original_max_pos)
                if raw_factor is None and "max_position_embeddings" in config:
                    scaling_factor = config["max_position_embeddings"] / int(original_max_pos)
        elif scaling_type == "llama3":
            for k in ("low_freq_factor", "high_freq_factor"):
                if k in params:
                    scaling_params[k] = params[k]
            if original_max_pos is not None:
                scaling_params["original_max_position_embeddings"] = int(original_max_pos)
        elif scaling_type == "longrope":
            for k in ("short_factor", "long_factor", "attention_factor"):
                if k in params:
                    scaling_params[k] = params[k]
            if original_max_pos is not None:
                scaling_params["original_max_position_embeddings"] = int(original_max_pos)
                if raw_factor is None and "max_position_embeddings" in config:
                    scaling_factor = config["max_position_embeddings"] / int(original_max_pos)
            if "max_position_embeddings" in config:
                scaling_params["max_position_embeddings"] = int(config["max_position_embeddings"])
        elif scaling_type == "dynamic":
            if "max_position_embeddings" in config:
                scaling_params["max_position_embeddings"] = int(config["max_position_embeddings"])
        elif scaling_type == "ntk_alpha_set":
            scaling_params["seq_length"] = int(config.get("seq_length", 2048))
            scaling_params["max_position_embeddings"] = int(config.get("max_position_embeddings", 8 * 1024))
        elif scaling_type == "proportional":
            scaling_params["partial_rotary_factor"] = partial

        raw_section = params.get("mrope_section")
        mrope_section = tuple(raw_section) if raw_section is not None else default_mrope_section
        if mrope_interleaved is None:
            mrope_interleaved = bool(params.get("mrope_interleaved", False))

        return cls(
            head_dim=head_dim,
            rotary_dim=rotary_dim,
            base=base,
            max_position=max_position,
            scaling_type=scaling_type,
            scaling_factor=scaling_factor,
            scaling_params=scaling_params,
            is_neox_style=is_neox_style,
            mrope_section=mrope_section,
            mrope_interleaved=mrope_interleaved,
        )

    def table_key(self) -> tuple[Any, ...]:
        """仅包含决定 cos/sin 数值的字段，用作跨层、跨主/草稿模型的表缓存键。"""
        params = tuple(sorted((k, tuple(v) if isinstance(v, list) else v) for k, v in self.scaling_params.items()))
        return (
            self.head_dim,
            self.rotary_dim,
            self.base,
            self.max_position,
            self.scaling_type,
            self.scaling_factor,
            params,
        )

    @staticmethod
    def _extract_rope_params(config: Mapping[str, Any], layer_type: Optional[str]) -> dict[str, Any]:
        params = config.get("rope_parameters")
        if params is None:
            params = config.get("rope_scaling")
        if not params:
            return {}
        if all(isinstance(v, Mapping) for v in params.values()):
            if layer_type is None:
                raise ValueError(f"rope parameters are grouped by layer type {sorted(params)}; pass layer_type")
            if layer_type not in params:
                raise ValueError(f"no rope parameters for layer_type={layer_type!r}; available: {sorted(params)}")
            return dict(params[layer_type])
        return dict(params)
