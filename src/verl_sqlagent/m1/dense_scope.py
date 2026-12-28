"""Restrict the DEVICE dense LoRA update scope to adapters, never MoE routing tables."""


class DenseAdapterScope:
    """Use as a mixin before the native colocated vLLM worker extension.

    In the inspected veRL LoRA-only branch the sole full-model iteration
    repairs MoE expert maps. Dense Qwen3 has no such maps. vLLM-DEVICE 0.21
    has no RoutedExperts symbol. All adapter communication stays upstream.
    """

    def _iter_all_models(self):
        if getattr(self, "_sqlagent_lora_only", False):
            return iter(())
        return super()._iter_all_models()

    def update_weights_from_ipc(self, peft_config=None, base_sync_done=False, use_shm=False):
        cfg = self.model_runner.vllm_config
        hf = cfg.model_config.hf_config
        if (
            not peft_config
            or not base_sync_done
            or self._is_qat_model
            or self._is_modelopt_qat
            or cfg.model_config.quantization is not None
            or cfg.speculative_config is not None
            or hf.model_type != "qwen3"
            or hf.architectures != ["Qwen3ForCausalLM"]
            or getattr(hf, "num_experts", 0)
            or any(
                getattr(layer, "expert_map_manager", None) is not None
                or "MoE" in type(layer).__name__
                or "RoutedExperts" in type(layer).__name__
                for layer in self.model_runner.model.modules()
            )
        ):
            raise ValueError("SINGLE scope is restricted to dense Qwen3 LoRA updates")
        self._sqlagent_lora_only = True
        try:
            print("DEVICE dense Qwen3: adapter-only IPC, no MoE maps", flush=True)
            return super().update_weights_from_ipc(
                peft_config=peft_config, base_sync_done=base_sync_done, use_shm=use_shm
            )
        finally:
            self._sqlagent_lora_only = False
