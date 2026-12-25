"""Optional PEFT adapter loading for query encoding."""

import logging

logger = logging.getLogger("search_api")


def _adapter_keys(adapter_path: str) -> set[str]:
    from peft.utils.save_and_load import load_peft_weights

    return set(load_peft_weights(adapter_path, device="cpu"))


def merge_query_adapter(model, adapter_path: str):
    """Merge an adapter into the Qwen wrapper or its inner query backbone."""
    from peft import PeftModel, get_peft_model_state_dict

    keys = _adapter_keys(adapter_path)
    if not keys:
        raise ValueError(f"LoRA adapter {adapter_path} contains no weights")
    # BiQwen3 adapters use the inner model's language_model and visual names.
    # Adapters trained on the generation wrapper retain the extra model prefix.
    inner = any(
        key.startswith(("base_model.model.language_model.", "base_model.model.visual."))
        for key in keys
    )
    target = model.model if inner else model
    logger.info("Loading LoRA adapter from %s...", adapter_path)
    adapted = PeftModel.from_pretrained(target, adapter_path)
    expected = set(get_peft_model_state_dict(adapted))
    if keys != expected:
        missing = len(expected - keys)
        unexpected = len(keys - expected)
        raise ValueError(
            f"LoRA adapter {adapter_path} does not match the query model "
            f"({missing} missing and {unexpected} unexpected weights)"
        )
    merged = adapted.merge_and_unload()
    if inner:
        model.model = merged
    else:
        model = merged
    logger.info("LoRA adapter merged into the query backbone")
    return model
