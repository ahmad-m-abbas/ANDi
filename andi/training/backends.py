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


def build_lightning(config, model=None, datamodule=None):
    if config.trainer.backend != 'lightning':
        raise ValueError('Lightning must be explicitly selected')
    module_type = training_backend(config.trainer.backend)
    model = instantiate(config.model) if model is None else model
    module = module_type(model=model, objective=instantiate(config.objective),
                         diffusion_factory=instantiate(config.trainer.diffusion),
                         objective_config=dict(config.training),
                         optimizer_factory=instantiate(config.trainer.optimizer),
                         scheduler_factory=instantiate(config.trainer.scheduler),
                         ema_decay=config.training.ema_decay,
                         augmentation_seed=config.trainer.augmentation_seed,
                         ema_warmup=config.trainer.ema_warmup,
                         recovery_config=OmegaConf.to_container(OmegaConf.create(dict(
                             model=config.model, objective=config.objective, training=config.training,
                             data=config.data.adapter, diffusion=config.trainer.diffusion,
                             optimizer=config.trainer.optimizer, scheduler=config.trainer.scheduler)),
                             resolve=True, throw_on_missing=True))
    data = instantiate(config.data.adapter) if datamodule is None else datamodule
    return module, data


def fit_lightning(config, source, checkpoint=None, overrides=()):
    import resource
    import time
    from andi.runtime.allocation import require_allocation
    from andi.runtime.configuration import absolute_path, validate
    from andi.runtime.records import prepare_run, record_event
    allocation = require_allocation()
    config = validate(config)
    if config.trainer.backend != 'lightning':
        raise ValueError('Lightning must be explicitly selected')
    if checkpoint is not None:
        checkpoint = str(absolute_path(checkpoint))
    if source.get('dirty') or not source.get('revision'):
        raise ValueError('Deploy a reviewed clean source revision')
    attempt = prepare_run(config, overrides, allocation=allocation, source=source)
    started = time.perf_counter()
    module = None
    record_event(attempt, 'running', backend='lightning', precision='32-true',
                 recovery_checkpoint=checkpoint)
    try:
        module, data = build_lightning(config)
        from pytorch_lightning import Trainer
        trainer = Trainer(**OmegaConf.to_container(config.trainer.options, resolve=True))
        trainer.fit(module, datamodule=data, ckpt_path=checkpoint)
        if trainer.interrupted:
            raise KeyboardInterrupt('Lightning fit interrupted')
        trainer.save_checkpoint(attempt / 'recovery.ckpt')
    except BaseException as error:
        record_event(attempt, 'interrupted' if isinstance(error, KeyboardInterrupt) else 'failed',
                     error=type(error).__name__, progress=module.progress if module else {},
                     seconds=time.perf_counter() - started, exit_code=1,
                     memory={'max_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
        raise
    record_event(attempt, 'completed', progress=module.progress,
                 seconds=time.perf_counter() - started, exit_code=0,
                 memory={'max_rss_kib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},
                 recovery_checkpoint=str(attempt / 'recovery.ckpt'))
    return trainer
