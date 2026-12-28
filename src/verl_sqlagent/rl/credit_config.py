"""The sole training changes are the registered estimator and its two transport plugins."""

from verl_sqlagent.m1.runtime import ROOT

LOOP = ROOT / "configs/agent_credit.yaml"
PLUGIN = "pkg://verl_sqlagent.rl.credit_plugin"


def with_transport(cfg):
    from omegaconf import OmegaConf

    return OmegaConf.merge(
        cfg,
        {
            "actor_rollout_ref": {"rollout": {"agent": {"agent_loop_config_path": str(LOOP)}}},
            "reward": {
                "reward_manager": {
                    "source": "importlib",
                    "name": "CreditManager",
                    "module": {"path": PLUGIN},
                }
            },
        },
    )


def register_estimator():
    """Import on each driver and Ray training process before trainer initialization."""
    from verl.trainer.ppo.core_algos import get_adv_estimator_fn

    from verl_sqlagent.algo.mt_sql_credit import _registered_credit

    if get_adv_estimator_fn("mt_sql_credit") is not _registered_credit:
        raise RuntimeError("the estimator registry is not bound to this project")
