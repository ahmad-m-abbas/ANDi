import os
import time


class Tracking:
    def __init__(self, mode, run_id, directory, config, hourly_rate=0.0, project="andi-bender-reproduction"):
        self.start = time.perf_counter()
        self.hourly_rate = hourly_rate
        self.run = None
        if mode != "disabled":
            import wandb
            os.environ.setdefault("WANDB_BASE_URL", "https://api.forge.coreweave.com")
            os.environ["WANDB_DISABLE_CODE"] = "true"
            self.run = wandb.init(
                entity="ahmad-abbas176", project=project,
                id=run_id, name=run_id, resume="never", mode=mode,
                dir=str(directory), config=config, settings=wandb.Settings(save_code=False),
            )

    def log(self, metrics, step=None, commit=None):
        elapsed = time.perf_counter() - self.start
        values = dict(metrics, elapsed_seconds=elapsed, tracked_gpu_hours=elapsed / 3600,
                      cost_is_priced=self.hourly_rate > 0)
        if self.hourly_rate > 0:
            values["estimated_cost"] = elapsed / 3600 * self.hourly_rate
        if self.run:
            self.run.log(values, step=step, commit=commit)
        return values

    def finish(self, success):
        if self.run:
            self.run.finish(exit_code=0 if success else 1)
