```python
timeout = config.get("timeout", 30)

try:
    rank = config["rank"]
except KeyError as exc:
    raise ValueError("config must include 'rank'") from exc
```
```python
timeout = config["timeout"]
rank = config["rank"]
```
```python
class MeshUtils:
    @staticmethod
    def normalize_rank(rank: int) -> int:
        return max(rank, 0)
```
```python
class MeshUtils:
    def normalize_rank(self, rank: int) -> int:
        return max(rank, 0)
```
```python
subprocess.run(["/usr/bin/git", "status"], check=True, shell=False)
```
```python
subprocess.run("git status", shell=True, check=True)
```
```python
from hyper_parallel.core.dtensor._utils import differentiable_all_reduce

result = differentiable_all_reduce(tensor, "sum", group)
```
```python
import torch.distributed as dist

dist.all_reduce(tensor, group=group)
```