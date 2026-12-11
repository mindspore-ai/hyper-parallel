```python
# Before: Python state and an unregistered tensor — frozen at trace time in the joint graph
self.calls += 1
self.cached = torch.zeros(hidden, device=x.device)  # plain attribute: lifted as a constant

# After: registered state is a graph input, and its updates are replayed every step
self.register_buffer("calls", torch.zeros((), dtype=torch.long))
self.register_buffer("cached", torch.zeros(hidden), persistent=False)
self.calls.add_(1)
self.cached.mul_(0.9).add_(x.detach().mean(dim=0))
```
```python
torch._check_index(
    ((flat_ids >= 0) & (flat_ids < padded_num_embeddings)).all().item(),
    lambda: "Engram hash requested a row outside the padded table",
)
owner = torch.div(flat_ids, num_local_rows, rounding_mode="floor").long()
counts = owner.new_zeros(ep_size).scatter_add_(0, owner, torch.ones_like(owner))
received = ep_exchange_counts(counts, ep_group)
send_splits = ep_split_sizes(counts, flat_ids.numel())
recv_splits = ep_split_sizes(received)
```
```python
import torch.distributed._functional_collectives as funcol

# Before: in-place eager collective — its completion wait is not traced, so replay can read unreduced data
reduced = tensor.contiguous()
torch.distributed.all_reduce(reduced, group=group)
return reduced

# After: one code path for eager and graph — functional, returns the reduced tensor
return funcol.all_reduce(tensor.contiguous(), "sum", group)
```