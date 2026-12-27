import os
import platform
import re
import socket
import subprocess


def require_allocation():
    job = os.environ.get('SLURM_JOB_ID', '')
    if not job.isdigit():
        raise RuntimeError('Experiment computation requires an approved Slurm allocation')
    result = subprocess.run(['scontrol', 'show', 'job', '-o', job],
                            check=True, capture_output=True, text=True, timeout=10).stdout
    fields = dict(re.findall(r'(\w+)=(\S+)', result))
    if fields.get('JobId') != job or fields.get('JobState') != 'RUNNING':
        raise RuntimeError('Slurm allocation is not running')
    user = re.search(r'\((\d+)\)', fields.get('UserId', ''))
    if user is None or int(user.group(1)) != os.getuid():
        raise RuntimeError('Slurm allocation belongs to another user')
    nodes = subprocess.run(['scontrol', 'show', 'hostnames', fields['NodeList']],
                           check=True, capture_output=True, text=True, timeout=10).stdout.split()
    if socket.gethostname().split('.')[0] not in [node.split('.')[0] for node in nodes]:
        raise RuntimeError('Computation is forbidden on login nodes')
    return {'slurm_id': job, 'node': socket.gethostname(),
            'dependency': fields.get('Dependency', '(null)')}


def require_record_host():
    if platform.system() != 'Darwin':
        return require_allocation()
    return {'slurm_id': None, 'node': socket.gethostname(), 'dependency': None}


def single_cuda_environment(include_capability=False):
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Inference requires one allocated CUDA device')
    env = dict(device=torch.cuda.get_device_name(), torch=str(torch.__version__),
               cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())
    if include_capability:
        env['capability'] = list(torch.cuda.get_device_capability())
    return env
