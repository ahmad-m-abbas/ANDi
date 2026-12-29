import hydra
from hydra.core.hydra_config import HydraConfig
from hydra.types import RunMode

from andi.runtime.allocation import require_allocation
from andi.runtime.configuration import SOURCE


def experiment_main(name, run):
    @hydra.main(version_base='1.3', config_path=str(SOURCE / 'conf'), config_name=name)
    def main(config):
        hydra_config = HydraConfig.get()
        if hydra_config.mode != RunMode.RUN or hydra_config.job.chdir:
            raise ValueError('The experiment requires a single run without a working-directory change')
        run(config, hydra_config.overrides.task, require_allocation())

    return main


def freeze_subject_roles(config, roles):
    if config.run.subjects and config.run.subjects != roles:
        raise ValueError('Configured subject roles differ from the frozen ordered roles')
    config.run.subjects = roles
