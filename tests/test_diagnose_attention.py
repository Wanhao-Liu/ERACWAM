from scripts import diagnose_attention


def test_diagnose_attention_loads_task_config():
    cfg = diagnose_attention.load_cfg()

    assert cfg.model._target_ == "fastwam.runtime.create_fastwam_idm"
    assert bool(cfg.model.action_dit_config.factored_action) is True
    assert int(cfg.model.action_dit_config.num_actuators) == 3


def test_diagnose_attention_val_dataset_uses_checkpoint_stats():
    cfg = diagnose_attention.load_cfg()
    ds_cfg = diagnose_attention.dataset_cfg_for_checkpoint(cfg)

    assert bool(ds_cfg.is_training_set) is False
    assert str(ds_cfg.pretrained_norm_stats).endswith("dataset_stats.json")
