import os
import json
import subprocess
import uuid
import tempfile
import torch

from mango.paths import ROOT_DIR


ISAAC_CONDA_EXE = os.environ.get("CONDA_EXE", "conda")
ISAAC_CONDA_ENV = os.getenv("MANGO_ISAAC_ENV", "isaac")


def _build_isaac_python_cmd():
    return [ISAAC_CONDA_EXE, "run", "-n", ISAAC_CONDA_ENV, "python"]


def _build_isaac_subprocess_env():
    env = os.environ.copy()
    env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    return env


def _load_result(path, q_shape):
    result = torch.load(path, map_location="cpu", weights_only=True)
    success = result["success"]
    q = result["q_isaac"]
    pose = result["object_pose"]
    if success.shape != (q_shape[0],) or success.dtype != torch.bool:
        raise ValueError("Isaac returned invalid success flags.")
    if q.shape != q_shape or not torch.isfinite(q).all():
        raise ValueError("Isaac returned invalid joint configurations.")
    if pose.shape != (q_shape[0], 7) or not torch.isfinite(pose).all():
        raise ValueError("Isaac returned invalid object poses.")
    if not torch.allclose(pose[:, 3:].norm(dim=1), pose.new_ones(len(q)), atol=1e-4):
        raise ValueError("Isaac returned invalid object quaternions.")
    return success, q, pose


def validate_isaac(robot_name, object_name, q_batch, gpu: int = 0, work_dir=None):
    """Validate in an Isaac subprocess with private input and result files."""
    tmp_root = os.fspath(work_dir) if work_dir is not None else os.path.join(ROOT_DIR, "tmp")
    os.makedirs(tmp_root, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"isaac_{gpu}_", dir=tmp_root) as job_dir:
        q_file_path = os.path.join(job_dir, "q.pt")
        ret_file_path = os.path.join(job_dir, "result.pt")
        torch.save(q_batch, q_file_path)
        args = _build_isaac_python_cmd() + [
            os.path.join(ROOT_DIR, 'evaluation/isaac/isaac_main.py'),
            '--robot_name', robot_name,
            '--object_name', object_name,
            '--batch_size', str(q_batch.shape[0]),
            '--q_file', q_file_path,
            '--ret_file', ret_file_path,
            '--gpu', '0',
        ]
        ret = subprocess.run(args, capture_output=True, text=True, env=_build_isaac_subprocess_env())
        if ret.returncode != 0 or not os.path.isfile(ret_file_path):
            raise RuntimeError(
                f"Isaac validation failed for {robot_name}/{object_name} "
                f"(exit {ret.returncode}).\n{ret.stdout}\n{ret.stderr}"
            )
        return _load_result(ret_file_path, q_batch.shape)


def launch_isaac_multi(robot_name, object_names, q_batch, gpu: int = 0, work_dir=None):
    """
    Launch multi-object Isaac validation without waiting for it to finish.
    """
    if len(object_names) != q_batch.shape[0]:
        raise ValueError(f"Expected {q_batch.shape[0]} object names, got {len(object_names)}.")

    tmp_root = os.fspath(work_dir) if work_dir is not None else os.path.join(ROOT_DIR, 'tmp')
    os.makedirs(tmp_root, exist_ok=True)
    run_id = uuid.uuid4().hex
    q_file_path = os.path.join(tmp_root, f'q_list_validate_{gpu}_{run_id}.pt')
    object_names_file_path = os.path.join(tmp_root, f'object_names_validate_{gpu}_{run_id}.json')
    ret_file_path = os.path.join(tmp_root, f'isaac_main_ret_{gpu}_{run_id}.pt')
    stdout_log_path = os.path.join(tmp_root, f'isaac_main_stdout_{gpu}_{run_id}.log')
    stderr_log_path = os.path.join(tmp_root, f'isaac_main_stderr_{gpu}_{run_id}.log')

    torch.save(q_batch, q_file_path)
    with open(object_names_file_path, 'w') as f:
        json.dump(list(object_names), f)

    args = _build_isaac_python_cmd() + [
        os.path.join(ROOT_DIR, 'evaluation/isaac/isaac_main.py'),
        '--robot_name', robot_name,
        '--object_names_file', object_names_file_path,
        '--batch_size', str(q_batch.shape[0]),
        '--q_file', q_file_path,
        '--ret_file', ret_file_path,
        '--gpu', '0',
    ]

    stdout_log = open(stdout_log_path, 'x')
    stderr_log = open(stderr_log_path, 'x')
    try:
        process = subprocess.Popen(
            args,
            stdout=stdout_log,
            stderr=stderr_log,
            text=True,
            env=_build_isaac_subprocess_env(),
        )
    finally:
        stdout_log.close()
        stderr_log.close()

    return {
        'process': process,
        'q_shape': tuple(q_batch.shape),
        'robot_name': robot_name,
        'keep_logs': work_dir is not None,
        'q_file_path': q_file_path,
        'object_names_file_path': object_names_file_path,
        'ret_file_path': ret_file_path,
        'stdout_log_path': stdout_log_path,
        'stderr_log_path': stderr_log_path,
    }


def collect_isaac_multi(isaac_job):
    """
    Wait for an async multi-object Isaac validation job and return its result.
    """
    ret = isaac_job['process']
    return_code = ret.wait()
    stdout_log_path = isaac_job['stdout_log_path']
    stderr_log_path = isaac_job['stderr_log_path']
    ret_file_path = isaac_job['ret_file_path']

    def read_logs():
        stdout_text = ""
        stderr_text = ""
        if os.path.exists(stdout_log_path):
            with open(stdout_log_path, 'r') as f:
                stdout_text = f.read().strip()
        if os.path.exists(stderr_log_path):
            with open(stderr_log_path, 'r') as f:
                stderr_text = f.read().strip()
        return stdout_text, stderr_text

    try:
        if return_code != 0 or not os.path.isfile(ret_file_path):
            stdout_text, stderr_text = read_logs()
            raise RuntimeError(
                f"Isaac multi-object validation failed for {isaac_job['robot_name']} "
                f"(exit {return_code}).\n{stdout_text}\n{stderr_text}"
            )
        return _load_result(ret_file_path, isaac_job["q_shape"])
    finally:
        paths = [isaac_job['q_file_path'], isaac_job['object_names_file_path'], ret_file_path]
        if not isaac_job.get('keep_logs', False):
            paths.extend([stdout_log_path, stderr_log_path])
        for path in paths:
            if os.path.exists(path):
                os.remove(path)
