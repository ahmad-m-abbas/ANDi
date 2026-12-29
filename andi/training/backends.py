from hydra.utils import instantiate
from omegaconf import OmegaConf


def training_backend(name):
    if name == 'reference':
        from andi.training.train import train
        return train
    if name == 'lightning':
        from andi.training.lightning import DiffusionModule
        return DiffusionModule
    raise ValueError(f'Unknown training backend: {name}')


def recovery_configuration(config):
    values = dict(model=config.model, objective=config.objective, training=config.training,
                  data=config.training_profile, diffusion=config.trainer.diffusion,
                  optimizer=config.trainer.optimizer, scheduler=config.trainer.scheduler)
    return OmegaConf.to_container(OmegaConf.create(values), resolve=True, throw_on_missing=True)


def build_module(config, model):
    module_type = training_backend(config.trainer.backend)
    return module_type(model=model, objective=instantiate(config.objective),
                       diffusion_factory=instantiate(config.trainer.diffusion),
                       objective_config=dict(config.training),
                       optimizer_factory=instantiate(config.trainer.optimizer),
                       scheduler_factory=instantiate(config.trainer.scheduler),
                       ema_decay=config.training.ema_decay,
                       augmentation_seed=config.trainer.augmentation_seed,
                       ema_warmup=config.trainer.ema_warmup,
                       recovery_config=recovery_configuration(config))


def build_lightning(config, model=None, datamodule=None):
    if config.trainer.backend != 'lightning':
        raise ValueError('Lightning must be explicitly selected')
    model = instantiate(config.model) if model is None else model
    data = instantiate(config.training_profile.data_module) if datamodule is None else datamodule
    return build_module(config, model), data


def validate_fit(config, source, checkpoint):
    from andi.runtime.configuration import absolute_path, validate
    config = validate(config, action='training')
    if config.trainer.backend != 'lightning':
        raise ValueError('Lightning must be explicitly selected')
    if source.get('dirty') or not source.get('revision'):
        raise ValueError('Deploy a reviewed clean source revision')
    return config, str(absolute_path(checkpoint)) if checkpoint is not None else None


def execution_details(module, started, recovery):
    import resource
    import time
    return dict(progress=module.progress.copy() if module is not None else {},
                seconds=time.perf_counter() - started,
                memory={'max_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},
                recovery_checkpoint=recovery.latest)


def execute_fit(config, attempt, checkpoint):
    import time
    from pytorch_lightning import Trainer
    from andi.runtime.records import record_event
    from andi.training.recovery import RecoveryCheckpoint
    recovery = RecoveryCheckpoint(attempt, config.trainer.recovery_every_n_steps)
    started, module = time.perf_counter(), None
    try:
        module, data = build_lightning(config)
        trainer = Trainer(callbacks=[recovery], **OmegaConf.to_container(config.trainer.options, resolve=True))
        trainer.fit(module, datamodule=data, ckpt_path=checkpoint)
        if trainer.interrupted:
            raise KeyboardInterrupt('Lightning fit interrupted')
    except BaseException as error:
        status = 'interrupted' if isinstance(error, KeyboardInterrupt) else 'failed'
        record_event(attempt, status, error=type(error).__name__, exit_code=1,
                     **execution_details(module, started, recovery))
        raise
    record_event(attempt, 'completed', exit_code=0, **execution_details(module, started, recovery))
    return trainer


def fit_lightning(config, source, checkpoint=None, overrides=()):
    from andi.runtime.allocation import require_allocation
    from andi.runtime.records import prepare_run, record_event
    allocation = require_allocation()
    config, checkpoint = validate_fit(config, source, checkpoint)
    attempt = prepare_run(config, overrides, allocation=allocation, source=source)
    record_event(attempt, 'running', backend='lightning', precision='32-true', recovery_checkpoint=checkpoint)
    return execute_fit(config, attempt, checkpoint)
