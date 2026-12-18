"""VGA model adapter — config and weight management for VGA/WAN models."""

from wall_wm.model.registry import register_model


@register_model("wan")
class VGAModelAdapter:
    """Adapter for VGA (Video Generation Action) model family.

    Handles:
    - VGAModelConfig (typed dataclass) yaml save/load
    - Pipeline-based weight loading (multi-file, hash matching)
    """

    def save_model_config(self, model_config, path: str):
        """Save VGA model config as yaml (dataclass serialization)."""
        import dataclasses

        import yaml

        if dataclasses.is_dataclass(model_config):
            data = dataclasses.asdict(model_config)
        elif hasattr(model_config, "to_dict"):
            data = model_config.to_dict()
        else:
            data = dict(model_config)
        with open(path, "w") as f:
            yaml.safe_dump(data, f, sort_keys=False)

    def load_model_config(self, path: str, **kwargs):
        """Load VGA model config from yaml.

        Accepts either a plain ``model:``-section yaml or a full TrainConfig
        yaml (in which case the ``model:`` sub-section is extracted).
        """
        import dataclasses

        import yaml

        from wall_wm.model.vga.config import VGAModelConfig

        with open(path) as f:
            data = yaml.safe_load(f) or {}
        if isinstance(data, dict) and "model" in data and "model_type" in data:
            data = data["model"]
        field_names = {f.name for f in dataclasses.fields(VGAModelConfig)}
        return VGAModelConfig(**{k: v for k, v in data.items() if k in field_names})

    def load_weights(self, model, path: str, **kwargs):
        """Load VGA weights via pipeline model_manager."""
        from wall_wm.utils.io import load_state_dict

        state_dict = load_state_dict(path)
        model.load_state_dict(state_dict, strict=False)
        return model
