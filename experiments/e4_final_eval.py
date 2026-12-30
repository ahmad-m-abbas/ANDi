import sys
from pathlib import Path
from time import perf_counter

from omegaconf import OmegaConf

from andi.evaluation.archive import score_archive
from andi.evaluation.author import author_split, validate_author_kernels
from andi.runtime.artifacts import read_json
from andi.runtime.configuration import validate, validate_author_settings, validate_inputs
from andi.runtime.entrypoint import experiment_main, freeze_subject_roles
from andi.runtime.records import attempt_execution, evaluation_execution, prepare_run, record_event, resolve_source


def run(config, overrides, allocation):
    if config.run.experiment != 'e4' or config.experiment.action != 'inference' or config.trainer.backend != 'reference':
        raise ValueError('Use the approved E4 final EMA evaluation')
    if config.evaluation.path_to_csv != config.data.test_split:
        raise ValueError('E4 final evaluation requires the original test split')
    subjects = author_split(config.data.test_split, 'scans_test.csv', 251)
    freeze_subject_roles(config, {'test': subjects})
    config = validate(config, check_inputs=False)
    validate_author_settings(config.evaluation)
    validate_author_kernels(config.experiment.kernels)
    source, patch = resolve_source(config, None, '')
    if source['dirty'] or patch:
        raise ValueError('Deploy a reviewed clean revision')
    attempt = prepare_run(config, overrides, source=source, allocation=allocation,
                          command=[sys.executable, '-u', '-m', 'experiments.e4_final_eval', *sys.argv[1:]])
    with attempt_execution(attempt) as outcome:
        validate_inputs(config, check_inputs=True)
        checkpoint = Path(config.evaluation.model)
        complete = read_json(checkpoint.parent / 'completed.json')
        if (complete['step'] != 252106 or complete['checkpoint'] != str(checkpoint) or not complete['finished'] or
                read_json(checkpoint.parent / 'source.json')['revision'] != source['revision']):
            raise ValueError('Final EMA is not from the completed E4 budget and revision')
        conf = OmegaConf.to_container(config.evaluation, resolve=True)
        maps, labels, times = infer(conf, attempt, subjects)
        with evaluation_execution(attempt, config) as evaluation:
            outcome['metrics'] = score_archive(config, conf, evaluation, maps, labels, times, subjects)
            outcome['evaluation'] = str(evaluation)


def infer(conf, attempt, subjects):
    import numpy as np
    import torch
    from accelerate import Accelerator, DistributedDataParallelKwargs
    from andi.data.brats import VOLUME_SHAPE
    from andi.data.loading import MRI_Volume
    from andi.evaluation.evaluate import image_batches, load_model
    from andi.evaluation.postprocessing import gmean
    from andi.runtime.allocation import single_cuda_environment

    single_cuda_environment()
    torch.manual_seed(conf['seed'])
    accelerator = Accelerator(mixed_precision='no', kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)])
    if accelerator.num_processes != 1:
        raise RuntimeError('E4 final evaluation requires one process')
    device = accelerator.device
    model, diffusion = load_model(conf, device)
    model, loader = accelerator.prepare(model, MRI_Volume(conf))
    maps = np.empty((len(subjects), *VOLUME_SHAPE), dtype=np.float32)
    labels = np.empty(maps.shape, dtype=bool)
    times = []
    with torch.no_grad():
        for row, (image, label) in enumerate(loader):
            started = perf_counter()
            batch, = image_batches(image, conf)
            deviations = diffusion.normative_diffusion(model, batch, conf['start'], conf['stop'],
                                                        conf['pyramid'], conf['discount']).cpu()
            reduced = gmean(deviations, dim=1).permute(1, 2, 3, 0).to(device).max(dim=0).values.cpu().numpy()
            if not np.isfinite(reduced).all():
                raise ValueError(f'Nonfinite score for {subjects[row]}')
            maps[row], labels[row] = reduced, label[0].cpu().numpy()
            times.append(perf_counter() - started)
            if (row + 1) % 25 == 0:
                record_event(attempt, 'running', progress={'subjects': row + 1})
    if len(times) != len(subjects):
        raise ValueError('Incomplete author cohort')
    return maps, labels, times


main = experiment_main('e4_final_eval', run)
if __name__ == '__main__':
    main()
