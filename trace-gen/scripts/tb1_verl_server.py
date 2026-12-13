"""veRL 0.6.1 server extension supporting bounded per-action generation.
The upstream token-in/token-out method always supplies max_tokens itself.
Keep its engine path, with a single explicitly bounded SamplingParams value.
"""

import ray
import uuid
from vllm import SamplingParams
from vllm.inputs import TokensPrompt
from verl.workers.rollout.replica import TokenOutput
from verl.workers.rollout.vllm_rollout.vllm_async_server import (
    vLLMHttpServerBase,
    vLLMReplica,
)


class CappedServer(vLLMHttpServerBase):
    async def generate(self, prompt_ids, sampling_params, request_id, image_data=None):
        assert self.model_config.lora_rank == 0 and image_data is None
        params = dict(sampling_params)
        maximum = min(
            int(params.pop("max_tokens")), self.config.max_model_len - len(prompt_ids)
        )
        assert maximum > 0
        params["logprobs"] = 0 if params.pop("logprobs", False) else None
        params.setdefault("repetition_penalty", 1.0)
        sampling = SamplingParams(max_tokens=maximum, **params)
        final = None
        # The manager uses a trajectory ID for replica affinity. The engine needs
        # a fresh ID for each turn: stop-string completion can leave an abort
        # pending while the next turn is already submitted.
        engine_request_id = request_id + "-" + uuid.uuid4().hex
        async for result in self.engine.generate(
            prompt=TokensPrompt(prompt_token_ids=prompt_ids),
            sampling_params=sampling,
            request_id=engine_request_id,
            lora_request=None,
        ):
            final = result
        assert final is not None
        output = final.outputs[0]
        tokens = list(output.token_ids)
        assert len(tokens) <= maximum
        logprobs = None
        if sampling.logprobs is not None:
            logprobs = [row[tokens[i]].logprob for i, row in enumerate(output.logprobs)]
        return TokenOutput(token_ids=tokens, log_probs=logprobs)


class CappedReplica(vLLMReplica):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.server_class = ray.remote(num_cpus=1)(CappedServer)
