"""Optional PEFT adapter loading for query encoding."""

import logging

logger = logging.getLogger("search_api")


def merge_query_adapter(model, adapter_path: str):
    """Merge a BiQwen3 adapter into the backbone used by query encoding.

    The published adapter is trained on ``Qwen3VLModel``. The serve model wraps
    that backbone in ``Qwen3VLForConditionalGeneration``, while query encoding
    calls ``model.model`` directly. Applying PEFT to the outer model lets it
    miss every adapter key without failing, so attach and merge on the inner
    backbone instead.
    """
    from peft import PeftModel

    logger.info("Loading LoRA adapter from %s...", adapter_path)
    model.model = PeftModel.from_pretrained(
        model.model, adapter_path
    ).merge_and_unload()
    logger.info("LoRA adapter merged into the query backbone")
    return model
