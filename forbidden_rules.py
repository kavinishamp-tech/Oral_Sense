from typing import Dict, List, Tuple


FORBIDDEN_KEYWORDS = {
    "residual", "skip_add", "skip", "inception", "multi_branch", "branch_fusion",
    "depthwise", "separable", "prototype", "metric_head", "attention",
    "self_attention", "channel_attention", "spatial_attention", "transformer"
}


def _has_forbidden_name(name: str) -> bool:
    n = name.lower().strip()
    for k in FORBIDDEN_KEYWORDS:
        if k in n:
            return True
    return False


def validate_config(config: Dict) -> Tuple[bool, List[str]]:
    """
    Returns:
        (is_valid, reasons)
    """
    reasons = []
    blocks = config.get("blocks", [])
    head = config.get("head", {})

    if not isinstance(blocks, list) or len(blocks) == 0:
        reasons.append("Config must contain non-empty 'blocks' list.")
        return False, reasons

    # Rule 1: No forbidden model-level naming
    model_name = str(config.get("model_name", ""))
    if _has_forbidden_name(model_name):
        reasons.append(f"Forbidden term found in model_name: {model_name}")

    # Rule 2: No forbidden block/operator names
    for i, b in enumerate(blocks):
        op = str(b.get("op", "")).lower()
        if _has_forbidden_name(op):
            reasons.append(f"Forbidden op in block {i}: {op}")

        # Rule 3: explicitly disallow parallel branches / skip metadata
        if b.get("parallel", False):
            reasons.append(f"Parallel branch not allowed in block {i}.")
        if b.get("skip_from") is not None:
            reasons.append(f"Skip connection not allowed in block {i}.")
        if b.get("merge") in {"add", "concat"} and b.get("from") is not None:
            reasons.append(f"Graph merge from previous non-sequential paths not allowed in block {i}.")

        # Rule 4: disallow depthwise/separable flags if present
        if b.get("depthwise", False) or b.get("separable", False):
            reasons.append(f"Depthwise/separable not allowed in block {i}.")

    # Rule 5: head must be plain binary classifier head
    head_type = str(head.get("type", "plain_binary")).lower()
    if _has_forbidden_name(head_type):
        reasons.append(f"Forbidden head type: {head_type}")

    if head.get("prototype_mode", False):
        reasons.append("Prototype heads are not allowed.")

    # Rule 6: no external/pretrained hints in config
    if config.get("pretrained", False):
        reasons.append("Pretrained flag must be False.")
    if config.get("weights_path"):
        reasons.append("External weights_path not allowed.")

    return len(reasons) == 0, reasons