"""The same tied embedding, target mask, loss and gradient checks for both devices."""
from contextlib import nullcontext

STANDARD = dict(backend='standard')
CHUNKED = dict(backend='chunked', chunk_size=2)


class ProjectionParity:
    def compare(self, device, dtype, backend):
        import torch
        from kai_model.projection import linear_ce

        torch.manual_seed(30)
        embed = torch.nn.Embedding(320, 32, device=device)
        head = torch.nn.Linear(32, 320, bias=False, device=device)
        head.weight = embed.weight
        ids = torch.tensor([[1, 2, 3, 4], [3, 4, 1, 1]], device=device)
        labels = torch.tensor([[2, 3, 4, 5], [4, -100, -100, -100]], device=device)

        def run(policy):
            head.zero_grad(set_to_none=True)
            hidden = embed(ids) * .125
            hidden.retain_grad()
            calls = []
            hook = head.register_forward_pre_hook(lambda _, args: calls.append(len(args[0])))
            with torch.autocast(device, dtype=dtype, cache_enabled=False) if dtype else nullcontext():
                value = linear_ce(head, hidden, labels, policy, (4, 1))
            if policy == CHUNKED:
                self.assertEqual(calls, [2, 2, 1])
            (value / 5).backward()
            hook.remove()
            if policy == CHUNKED:
                self.assertEqual(calls[3:], [1, 2, 2])
            return value.detach(), hidden.grad, head.weight.grad

        expected = run(STANDARD)
        actual = run(backend)
        for x, y in zip(actual, expected, strict=True):
            torch.testing.assert_close(x, y, rtol=.02 if dtype else 2e-5, atol=.002 if dtype else 2e-6)
