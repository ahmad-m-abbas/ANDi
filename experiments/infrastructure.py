import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.types import RunMode

from andi.runtime.allocation import require_record_host
from andi.runtime.configuration import validate
from andi.runtime.records import prepare_run


@hydra.main(version_base='1.3', config_path='../conf', config_name='infrastructure')
def main(config):
    hydra_config = HydraConfig.get()
    if hydra_config.mode != RunMode.RUN or hydra_config.job.chdir:
        raise ValueError('Multiruns and working-directory changes require separate approval')
    config = validate(config)
    if config.experiment.action != 'prepare':
        raise ValueError('Only record preparation is implemented in this infrastructure stage')
    allocation = require_record_host()
    attempt = prepare_run(config, hydra_config.overrides.task, allocation=allocation)
    print(attempt)


if __name__ == '__main__':
    main()
