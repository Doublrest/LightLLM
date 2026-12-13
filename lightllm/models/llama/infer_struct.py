import torch
from lightllm.common.basemodel import InferStateInfo


class LlamaInferStateInfo(InferStateInfo):
    def init_some_extra_state(self, model):
        super().init_some_extra_state(model)
        if self.is_prefill:
            self.max_seq_len = self.max_kv_seq_len
        layers = getattr(model, "layers_infer", ())
        rope = next((layer.rope for layer in layers if getattr(layer, "rope", None) is not None), None)
        rope_cfg = getattr(rope, "config", None)
        if rope_cfg is not None and rope_cfg.scaling_type == "longrope":
            original = rope_cfg.scaling_params.get("original_max_position_embeddings")
            if original is not None and rope_cfg.max_position > original:
                is_long = self.b_seq_len > original
                token_is_long = (
                    torch.repeat_interleave(is_long, self.b_q_seq_len, output_size=self.position_ids.shape[0])
                    if self.is_prefill
                    else is_long
                )
                self.rope_position_ids = self.position_ids + token_is_long.to(self.position_ids.dtype) * original
        return
