from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional
import re

from hydra.core.config_store import ConfigStore
from omegaconf import MISSING, OmegaConf

AUTHOR_DRAW_PROTOCOL = 'author-global-155-slices'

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
    training_slices: Optional[str] = None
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
    dataset_path: Optional[str] = None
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
    author_replay: Dict[str, Any] = field(default_factory=dict)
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
    if output and (path == SOURCE or SOURCE in path.parents or
                   any((parent / '.git').exists() for parent in (path, *path.parents))):
        raise ValueError(f'Outputs must be outside source: {path}')
    return path


def validate_run(config):
    for key in ('experiment', 'run_id', 'attempt_id', 'evaluation_id'):
        identifier(config.run[key])
    if config.run.experiment not in ('infrastructure', 'e2', 'e3', 'e4', 'e5', 'e6', 'schedule_transfer',
                                     'threshold_transfer', 'checkpoint_transfer', 'paired_inference_results'):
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
    if config.experiment.action != 'prepare' and (not seen or any(not ids for ids in config.run.subjects.values())):
        raise ValueError('Scientific actions require nonempty ordered subject roles')


def required_inputs(config):
    action = config.experiment.action
    if action == 'compare' and config.run.experiment == 'paired_inference_results':
        return [(p, 'directory') for p in config.experiment.replays] + [
            (config.experiment.e1_component_summary, 'file'), (config.data.test_split, 'file')]
    if action == 'prepare':
        return []
    if action == 'inference':
        return [(config.evaluation.dataset_path, 'directory'),
                (config.evaluation.model, 'file'), (config.evaluation.path_to_csv, 'file')]
    if action == 'training':
        path = config.training.dataset_path
        if config.trainer.backend == 'lightning':
            path = config.training_profile.data_module.train_dataset.directory
        return [(path, 'directory')]
    if action == 'replay':
        inputs = config.experiment.get('inputs', {})
        return [(inputs.get('anomaly_maps'), 'directory'), (inputs.get('provenance'), 'file'),
                (config.evaluation.path_to_csv, 'file')]
    raise ValueError(f'Unsupported infrastructure action: {action}')


def validate_inputs(config, check_inputs):
    for value, kind in required_inputs(config):
        if not value:
            raise ValueError(f'Missing {config.experiment.action} input: {kind}')
        path = absolute_path(value)
        if check_inputs and not (path.is_dir() if kind == 'directory' else path.is_file()):
            raise FileNotFoundError(path)


def validate_author_settings(evaluation, *, overrides=None, allow_worker_override=False):
    author = OmegaConf.load(SOURCE / 'conf/eval.yml')
    expected = OmegaConf.to_container(author) | (overrides or {})
    excluded = {'dataset_path', 'path_to_csv', 'model', 'output', 'output_mf'}
    if allow_worker_override:
        excluded.add('workers')
    changed = [key for key, value in expected.items() if key not in excluded and evaluation.get(key) != value]
    if changed:
        raise ValueError(f'Preserve author evaluation settings: {", ".join(changed)}')


def validate_author_csv_names(evaluation):
    names = tuple(Path(evaluation[key]).name for key in ('output', 'output_mf'))
    if names != ('ANDi.csv', 'ANDi_mf.csv'):
        raise ValueError('Preserve the original control CSV names')


def validate_author_evaluation(config, allow_worker_override=False):
    evaluation = config.evaluation
    validate_author_csv_names(evaluation)
    if evaluation.dataset_path != config.data.path:
        raise ValueError('Evaluator dataset differs from the configured BraTS21 dataset')
    released = OmegaConf.load(SOURCE / 'conf/data/brats21.yaml').checkpoint
    if config.run.checkpoint_role != 'released-ema' or evaluation.model != released:
        raise ValueError('Use the pinned released EMA')
    validate_author_settings(evaluation, allow_worker_override=allow_worker_override)
    if config.trainer.backend != 'reference':
        raise ValueError('Use the reference backend configuration')


def validate_evaluation_outputs(config, fresh=False):
    directory = absolute_path(config.paths.evaluation, output=True) / 'original-csv-outputs'
    paths = [absolute_path(config.evaluation[key], output=True) for key in ('output', 'output_mf')]
    if len(set(paths)) != 2 or any(path.parent != directory for path in paths):
        raise ValueError('Use distinct CSV destinations inside this evaluation/original-csv-outputs')
    if fresh and any(path.exists() for path in paths):
        raise FileExistsError('Evaluation CSV output already exists')


def validate_protocol(config, archive_protocol=None):
    if config.run.seed != config.evaluation.seed:
        raise ValueError('Run and evaluator seeds differ')
    protocol = config.run.draw_protocol
    if protocol == AUTHOR_DRAW_PROTOCOL and config.evaluation.size_splits != 155:
        raise ValueError('Author-global protocol requires the original 155-slice layout')
    if config.experiment.action == 'replay' and archive_protocol is not None:
        archive_name, slice_count = archive_protocol
        if protocol == archive_name:
            if config.evaluation.size_splits != slice_count:
                raise ValueError(f'{archive_name} requires a {slice_count}-slice layout')
            return
    if config.experiment.action in ('inference', 'replay') and protocol != AUTHOR_DRAW_PROTOCOL:
        raise ValueError('Inference protocol requires a separately reviewed implementation')


def validate_evaluation(config, archive_protocol=None):
    validate_evaluation_outputs(config)
    validate_protocol(config, archive_protocol)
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


def validate(config, check_inputs=True, action=None, *, archive_protocol=None):
    config = OmegaConf.merge(OmegaConf.structured(Configuration), config)
    if action is not None:
        config.experiment.action = action
    OmegaConf.resolve(config)
    OmegaConf.to_container(config, resolve=True, throw_on_missing=True)
    validate_run(config)
    validate_output_paths(config)
    validate_subjects(config)
    validate_inputs(config, check_inputs)
    validate_evaluation(config, archive_protocol)
    validate_training(config)
    validate_backend(config)
    return config
