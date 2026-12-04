"""Names and provenance for the supported research models (no heavy imports)."""

MINI_ARCHITECTURES = {
    "deepseek_v41_mini": ("deepseek", "DeepSeekMiniEncoder"),
    "inkling2_mini": ("inkling", "Inkling2MiniEncoder"),
    # Keep the original identity and class for archived checkpoint replay.
    "glm54_mini": ("glm", "GLMMiniEncoder"),
    "qwen4_mini": ("qwen", "QwenMiniEncoder"),
    "timesfm3_mini": ("timesfm", "TimesFMMiniEncoder"),
    "multiscale_residual_mixer": ("financial", "MultiScaleResidualMixerEncoder"),
    "regime_linear_moe": ("financial", "RegimeLinearMoEEncoder"),
}
NEURAL_MODELS = ("transformer", *MINI_ARCHITECTURES)
# Explicit HPO-only additions remain separate from the general model catalog.
RESEARCH_NEURAL_MODELS = (
    "spectral_regime_moe",
    "progressive_patch_mixer",
    "spectral_patch_moe",
)
TRAINABLE_MODELS = ("lightgbm", *NEURAL_MODELS)
MODEL_NAMES = (*TRAINABLE_MODELS, "timesfm3_pretrained")

# The registered CSI300 campaign must reconstruct exactly the original model
# list, even when a new architecture becomes available for future research.
ARCHIVED_TRAINABLE_MODELS = (
    "lightgbm",
    "transformer",
    "deepseek_v41_mini",
    "glm54_mini",
    "qwen4_mini",
    "timesfm3_mini",
    "multiscale_residual_mixer",
    "regime_linear_moe",
)
# New general comparisons use Inkling in the loop-Transformer slot. Explicit
# glm54_mini requests still construct the original model, never an alias.
DEFAULT_TRAINABLE_MODELS = tuple(
    "inkling2_mini" if name == "glm54_mini" else name for name in ARCHIVED_TRAINABLE_MODELS
)

# Daily-panel experiments use a different model/batching adapter.
CROSS_SECTIONAL_MODELS = ("daily_transformer", "master_style", "quantformer_moe")
EXPERIMENTAL_MODEL_NAMES = (*MODEL_NAMES, *CROSS_SECTIONAL_MODELS)


def build_mini_encoder(name, **kwargs):
    from importlib import import_module

    if name not in MINI_ARCHITECTURES:
        raise ValueError(f"Unknown mini architecture: {name}")
    module, cls = MINI_ARCHITECTURES[name]
    return getattr(import_module(f"financial_ts.architectures.{module}"), cls)(**kwargs)
