from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional
import re

from hydra.core.config_store import ConfigStore
from omegaconf import MISSING, OmegaConf

SOURCE = Path(__file__).resolve().parents[2]
ConfigStore.instance().store(name='author_evaluation', node=OmegaConf.load(SOURCE / 'conf/eval.yml'))
ConfigStore.instance().store(name='author_training', node=OmegaConf.load(SOURCE / 'conf/train.yml'))
ConfigStore.instance().store(name='repository_paths', node={'split_root': str(SOURCE / 'splits/BraTS21')})


@dataclass
class Run:
    experiment: str = MISSING
    run_id: str = MISSING
    attempt_id: str = MISSING
    evaluation_id: str = MISSING
    output_root: str = MISSING
    local_root: str = MISSING
    checkpoint_role: str = MISSING
    selection_rule: str = MISSING
    source_file: Optional[str] = None
    seed: int = 73
    draw_protocol: str = MISSING
    subjects: Dict[str, List[str]] = field(default_factory=dict)


@dataclass
class Data:
    path: str = MISSING
    checkpoint: str = MISSING
    training_slices: str = MISSING
    split_root: str = MISSING
    train_split: str = MISSING
    validation_split: str = MISSING
    test_split: str = MISSING


@dataclass
class Evaluation:
    dataset_path: str = MISSING
    path_to_csv: str = MISSING
    batch_size: int = MISSING
    size_splits: int = MISSING
    workers: int = MISSING
    seed: int = MISSING
    output: str = MISSING
    output_mf: str = MISSING
    thr_start: float = MISSING
    thr_end: float = MISSING
    thr_step: float = MISSING
    kernel_size: int = MISSING
    rank: int = MISSING
    connectivity: int = MISSING
    start: int = MISSING
    stop: int = MISSING
    gmean: bool = MISSING
    max: bool = MISSING
    model: str = MISSING
    size: int = MISSING
    channels: int = MISSING
    noise_steps: int = MISSING
    beta_start: float = MISSING
    beta_end: float = MISSING
    pyramid: bool = MISSING
    simplex: bool = MISSING
    discount: float = MISSING


@dataclass
class Training:
    run_name: str = MISSING
    epochs: int = MISSING
    batch_size: int = MISSING
    dataset_path: str = MISSING
    workers: int = MISSING
    start_lr: float = MISSING
    target_lr: float = MISSING
    warmup_steps: float = MISSING
    ema_decay: float = MISSING
    horizontal_flip: Optional[float] = None
    train_continue: bool = False
    model: Optional[str] = None
    ema_model: Optional[str] = None
    opt: Optional[str] = None
    start_ckpt: int = MISSING
    save_ckpt: int = MISSING
    num_images: int = MISSING
    size: int = MISSING
    channels: int = MISSING
    noise_steps: int = MISSING
    beta_start: float = MISSING
    beta_end: float = MISSING
    pyramid: bool = MISSING
    simplex: bool = MISSING
    discount: float = MISSING


@dataclass
class Configuration:
    run: Run = field(default_factory=Run)
    data: Data = field(default_factory=Data)
    model: Dict[str, Any] = field(default_factory=dict)
    objective: Dict[str, Any] = field(default_factory=dict)
    trainer: Dict[str, Any] = field(default_factory=dict)
    training_profile: Dict[str, Any] = field(default_factory=dict)
    experiment: Dict[str, Any] = field(default_factory=dict)
    evaluation: Evaluation = field(default_factory=Evaluation)
    training: Training = field(default_factory=Training)
    paths: Dict[str, str] = field(default_factory=dict)


def identifier(value):
    if not re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,100}', value):
        raise ValueError(f'Invalid record ID: {value}')
    return value


def absolute_path(value, output=False):
    path = Path(value)
    if not path.is_absolute():
        raise ValueError(f'Absolute path required: {value}')
    path = path.resolve()
    if output and any((parent / '.git').exists() for parent in (path, *path.parents)):
        raise ValueError(f'Outputs must be outside source: {path}')
    return path


def validate_run(config):
    for key in ('experiment', 'run_id', 'attempt_id', 'evaluation_id'):
        identifier(config.run[key])
    if config.run.experiment not in ('infrastructure', 'e2', 'e3', 'e4', 'e5', 'e6'):
        raise ValueError('Unsupported experiment')
    for key in ('checkpoint_role', 'selection_rule', 'draw_protocol'):
        if not config.run[key].strip():
            raise ValueError(f'Missing run {key}')
    if config.run.seed < 0:
        raise ValueError('Seed must be nonnegative')


def validate_output_paths(config):
    if config.run.source_file is not None:
        absolute_path(config.run.source_file)
    for key in ('output_root', 'local_root'):
        absolute_path(config.run[key], output=True)
    for path in config.paths.values():
        absolute_path(path, output=True)


def validate_subjects(config):
    seen = set()
    for subjects in config.run.subjects.values():
        if len(set(subjects)) != len(subjects) or seen.intersection(subjects):
            raise ValueError('Subject roles must be ordered, unique and disjoint')
        seen.update(subjects)


def validate_inputs(config, check_inputs):
    for key, kind in (('path', 'directory'), ('checkpoint', 'file'),
                      ('training_slices', 'directory'), ('test_split', 'file')):
        path = absolute_path(config.data[key])
        if check_inputs and not (path.is_dir() if kind == 'directory' else path.is_file()):
            raise FileNotFoundError(path)


def validate_evaluation(config):
    for key in ('model', 'dataset_path', 'path_to_csv'):
        absolute_path(config.evaluation[key])
    for key in ('output', 'output_mf'):
        absolute_path(config.evaluation[key], output=True)
    if not 0 <= config.evaluation.start < config.evaluation.stop <= config.evaluation.noise_steps:
        raise ValueError('Invalid evaluation timestep range')
    if config.evaluation.thr_step <= 0 or config.evaluation.thr_start >= config.evaluation.thr_end:
        raise ValueError('Invalid evaluation threshold sweep')


def validate_training(config):
    if config.training.batch_size < 1 or config.training.epochs < 1:
        raise ValueError('Training batch size and epochs must be positive')
    if config.training.horizontal_flip is not None:
        raise ValueError('Augmentation requires a reviewed objective/data profile')


def validate_backend(config):
    backend = config.trainer.backend
    if backend not in ('reference', 'lightning'):
        raise ValueError('Select reference or lightning explicitly')
    if backend == 'lightning':
        validate_lightning(config)


def validate_lightning(config):
    if 'data_module' not in config.training_profile:
        raise ValueError('Lightning requires an explicit compatible training profile')
    if config.trainer.device != config.trainer.options.accelerator.replace('gpu', 'cuda'):
        raise ValueError('Model device and trainer accelerator differ')
    schedule = config.trainer.scheduler
    if not 0 < schedule.warmup_steps < schedule.steps_total:
        raise ValueError('Scheduler requires 0 < warmup_steps < steps_total')
    options = config.trainer.options
    if options.accelerator not in ('cpu', 'gpu') or options.devices != 1:
        raise ValueError('Only explicit single-device CPU/GPU adapters are validated')
    if options.precision != '32-true' or options.accumulate_grad_batches != 1:
        raise ValueError('Precision and accumulation changes need separate validation')
    if options.use_distributed_sampler or options.gradient_clip_val:
        raise ValueError('Distributed sampling and clipping need separate validation')
    interval = config.trainer.recovery_every_n_steps
    if not isinstance(interval, int) or isinstance(interval, bool) or interval < 1:
        raise ValueError('Recovery interval must be a positive number of updates')


def validate(config, check_inputs=True):
    config = OmegaConf.merge(OmegaConf.structured(Configuration), config)
    OmegaConf.resolve(config)
    OmegaConf.to_container(config, resolve=True, throw_on_missing=True)
    validate_run(config)
    validate_output_paths(config)
    validate_subjects(config)
    validate_inputs(config, check_inputs)
    validate_evaluation(config)
    validate_training(config)
    validate_backend(config)
    return config
