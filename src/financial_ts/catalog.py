"""Names and provenance for the supported research models (no heavy imports)."""

MINI_ARCHITECTURES = {
    "deepseek_v41_mini": ("deepseek", "DeepSeekMiniEncoder"),
    "glm54_mini": ("glm", "GLMMiniEncoder"),
    "qwen4_mini": ("qwen", "QwenMiniEncoder"),
    "timesfm3_mini": ("timesfm", "TimesFMMiniEncoder"),
    "multiscale_residual_mixer": ("financial", "MultiScaleResidualMixerEncoder"),
    "regime_linear_moe": ("financial", "RegimeLinearMoEEncoder"),
}
NEURAL_MODELS = ("transformer", *MINI_ARCHITECTURES)
# Explicit HPO-only additions; keep the archived benchmark/default catalog stable.
RESEARCH_NEURAL_MODELS = (
    "spectral_regime_moe",
    "progressive_patch_mixer",
    "spectral_patch_moe",
)
TRAINABLE_MODELS = ("lightgbm", *NEURAL_MODELS)
MODEL_NAMES = (*TRAINABLE_MODELS, "timesfm3_pretrained")

# Keep the archived eight-model campaign's default list stable. New daily-panel
# experiments are explicit opt-ins, and use a different model/batching adapter.
CROSS_SECTIONAL_MODELS = ("daily_transformer", "master_style", "quantformer_moe")
EXPERIMENTAL_MODEL_NAMES = (*MODEL_NAMES, *CROSS_SECTIONAL_MODELS)


def build_mini_encoder(name, **kwargs):
    from importlib import import_module

    if name not in MINI_ARCHITECTURES:
        raise ValueError(f"Unknown mini architecture: {name}")
    module, cls = MINI_ARCHITECTURES[name]
    return getattr(import_module(f"financial_ts.architectures.{module}"), cls)(**kwargs)
