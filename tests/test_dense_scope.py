from types import SimpleNamespace

import pytest

from verl_sqlagent.m1.dense_scope import DenseAdapterScope


class Native:
    _is_qat_model = False
    _is_modelopt_qat = False

    def _iter_all_models(self):
        yield self.model_runner.model

    def update_weights_from_ipc(self, peft_config, base_sync_done, use_shm):
        assert not list(self._iter_all_models())
        if use_shm:
            raise RuntimeError("test receiver failure")
        return peft_config, base_sync_done, use_shm


class Worker(DenseAdapterScope, Native):
    pass


def test_device_lora_scope_preserves_native_call_and_refuses_moe_or_base_updates():
    w = Worker()
    hf = SimpleNamespace(model_type="qwen3", architectures=["Qwen3ForCausalLM"])
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=hf, quantization=None), speculative_config=None
    )
    layers = [object()]
    w.model_runner = SimpleNamespace(
        model=SimpleNamespace(modules=lambda: iter(layers)), vllm_config=cfg
    )
    assert list(w._iter_all_models()) == [w.model_runner.model]
    peft = {"r": 32}
    assert w.update_weights_from_ipc(peft, True, False) == (peft, True, False)
    with pytest.raises(RuntimeError, match="receiver"):
        w.update_weights_from_ipc(peft, True, True)
    assert list(w._iter_all_models()) == [w.model_runner.model]
    for args in [(None, True), (peft, False)]:
        with pytest.raises(ValueError):
            w.update_weights_from_ipc(*args)
    hf.model_type = "qwen3_moe"
    with pytest.raises(ValueError):
        w.update_weights_from_ipc(peft, True)
    hf.model_type = "qwen3"
    layers.append(SimpleNamespace(expert_map_manager=object()))
    with pytest.raises(ValueError):
        w.update_weights_from_ipc(peft, True)
