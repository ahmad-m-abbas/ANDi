import csv
from pathlib import Path
from types import SimpleNamespace

from andi.evaluation.author import author_development_test, author_split
from andi.runtime.records import immutable_text

ARMS = ('mse', 'nll', 'hybrid')
DRAW_PROTOCOL = 'e5-fresh-paired-gaussian'


def roles(config, action):
    development, test = author_development_test(config)
    train = author_split(config.data.train_split, 'scans_train.csv', 938)
    if set(train).intersection(development + test):
        raise ValueError('Training and evaluation roles overlap')
    holdout = development[::5]
    if action == 'training':
        return {'train': train, 'selection': [subject for subject in development if subject not in holdout]}
    if config.experiment.arm == 'mse':
        return {'test': test}
    return {'calibration_fit': holdout[::2], 'calibration_check': holdout[1::2], 'test': test}


def require_fresh_config(config, action):
    exp, run = config.experiment, config.run
    if (run.experiment != 'e5' or exp.action != action or config.trainer.backend != 'reference' or
            config.trainer.device != 'cuda' or exp.arm not in ARMS or config.objective.loss_type != exp.arm or
            config.model.c_in != 4 or config.model.c_out != 8 or config.training.train_continue):
        raise ValueError('Use the E5 fresh eight-output reference configuration')
    if action == 'training':
        if exp.training_run != run.run_id or config.training.dataset_path != config.data.path:
            raise ValueError('Training requires its own E5 run and the configured BraTS21 directory')
        recipe = config.training
        if (run.draw_protocol != 'matched-pyramidal-batch64' or recipe.batch_size != 64 or
                recipe.epochs != 233 or not recipe.pyramid or recipe.simplex):
            raise ValueError('Use the matched 233-pass E5 pyramidal recipe with batch size 64')
    if action == 'inference' and (exp.training_run == run.run_id or
                                  config.evaluation.dataset_path != config.data.path or
                                  config.evaluation.path_to_csv != config.data.test_split):
        raise ValueError('Evaluation requires a distinct run and the ordered BraTS21 test split')


def healthy_dataset(config, role, directory, attempt):
    from torchvision import transforms
    from andi.data.loading import LMDBDataset
    from split_healthy import split_and_save

    directory.mkdir()
    split = directory / 'subjects.csv'
    with split.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['BraTS21ID'])
        writer.writerows((subject,) for subject in config.run.subjects[role])
    for subject in config.run.subjects[role]:
        (directory / subject).symlink_to(Path(config.data.path) / subject, target_is_directory=True)
    manifest = directory / 'slices.csv'
    floor = (64 if role == 'train' else 4) * 1024**3
    split_and_save(SimpleNamespace(data_set=str(directory), input_file=str(split), output_file=str(manifest),
                                  resolution=config.training.size, minimum_map_size=floor))
    immutable_text(attempt.parents[1] / f'{role}-slices.csv', manifest.read_text())
    return LMDBDataset(str(directory / 'healthy_slices'), transforms.Compose([]))
