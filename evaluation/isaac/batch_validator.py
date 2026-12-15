"""Single active Isaac worker with ordered, per-object result delivery."""
import torch

from evaluation.isaac.validate_utils import collect_isaac_multi, launch_isaac_multi


class BatchValidator:
    def __init__(self, limit, work_dir, record):
        self.limit = limit
        self.work_dir = work_dir
        self.record = record
        self.pending = []
        self.count = 0
        self.active = None

    def submit(self, robot, obj, initial, predicted, centers):
        count = predicted.shape[0]
        if self.pending and self.count + count > self.limit:
            self.flush()
        self.pending.append(dict(
            robot_name=robot, object_name=obj, initial_q=initial.detach().cpu(),
            predict_q=predicted.detach().cpu(), object_pc=centers.detach().cpu(),
        ))
        self.count += count
        if self.count >= self.limit:
            self.flush()

    def _deliver(self, items, success, isaac_q, object_pose):
        success = success.detach().cpu()
        isaac_q = isaac_q.detach().cpu()
        offset = 0
        for item in items:
            end = offset + len(item["predict_q"])
            self.record(**item, success=success[offset:end], isaac_q=isaac_q[offset:end],
                        object_pose=object_pose[offset:end])
            offset = end

    def _collect(self, wait):
        if self.active is None:
            return
        job, items = self.active
        if not wait and job["process"].poll() is None:
            return
        self._deliver(items, *collect_isaac_multi(job))
        self.active = None

    def flush(self, wait=False):
        """Poll on each flush. Drain all work before changing hands or saving results."""
        self._collect(wait=False)
        if not self.pending:
            if wait:
                self._collect(wait=True)
            return

        self._collect(wait=True)
        robot = self.pending[0]["robot_name"]
        q = torch.cat([item["predict_q"].detach().cpu() for item in self.pending], dim=0)
        names = []
        for item in self.pending:
            names.extend([item["object_name"]] * len(item["predict_q"]))

        if len(q) > self.limit:
            # A single oversized object must be reassembled before reporting it.
            chunks = []
            for start in range(0, len(q), self.limit):
                end = min(start + self.limit, len(q))
                print(f"[Isaac] Launching validation chunk: {end - start} grasps.")
                job = launch_isaac_multi(robot, names[start:end], q[start:end], gpu=0, work_dir=self.work_dir)
                chunks.append(collect_isaac_multi(job))
            self._deliver(self.pending, *(torch.cat(parts) for parts in zip(*chunks)))
        else:
            print(f"[Isaac] Launching async validation batch: {len(q)} grasps.")
            job = launch_isaac_multi(robot, names, q, gpu=0, work_dir=self.work_dir)
            self.active = job, self.pending
        self.pending = []
        self.count = 0
        if wait:
            self._collect(wait=True)
