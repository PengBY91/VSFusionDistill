"""Capture KD and detection gradients on one graph, without updating weights."""
from itertools import chain


def capture(student, dataset, indices, manifest_rows, teacher, original_loss=None):
    import torch
    from mmengine.dataset import pseudo_collate
    from rank_kd_runtime import RankKDHook, responses

    parameters = [p for p in chain(student.sonar_backbone.parameters(), student.sonar_neck.parameters())
                  if p.requires_grad]
    hook = RankKDHook(teacher, [])
    student.train()
    buffer_copies = [(b, b.detach().clone()) for b in student.buffers()]
    result = []
    try:
        for offset in range(0, 64, 8):
            chosen = manifest_rows[offset:offset + 8]
            batch = pseudo_collate([dataset[indices[row['sample']]] for row in chosen])
            samples = [r['sample'] for r in chosen]
            targets = hook.teacher_forward(batch.pop('teacher_batch'), samples)
            packed = student.data_preprocessor(batch, training=True)
            detection, selected = hook.kd_detection(
                student, original_loss or student.loss, packed['inputs'], packed['data_samples'])
            detection_total, _ = student.parse_losses(detection)
            bbox = next(value for key, value in detection.items() if key.endswith('/loss_bbox'))
            kd = responses(selected, targets)
            losses = dict(detection=detection_total, bbox=bbox, obj=kd['kd/loss_obj'], cls=kd['kd/loss_cls'])
            grads = {}
            for i, (key, value) in enumerate(losses.items()):
                assert torch.isfinite(value)
                gradients = torch.autograd.grad(value, parameters, allow_unused=True,
                                                retain_graph=(i < len(losses) - 1))
                grads[key] = torch.cat([g.detach().flatten() if g is not None else p.new_zeros(p.numel())
                                       for p, g in zip(parameters, gradients)])
                assert torch.isfinite(grads[key]).all()
            norms = {k: torch.linalg.vector_norm(v).item() for k, v in grads.items()}
            comparisons = {}
            for key in ('obj', 'cls'):
                for against in ('detection', 'bbox'):
                    norm = norms[against]
                    product = norms[key] * norm
                    cosine = float(torch.dot(grads[key], grads[against]).item() / product) if product > 1e-20 else None
                    comparisons[f'{key}_vs_{against}'] = dict(
                        ratio=norms[key] / norm if norm > 1e-10 else None,
                        cosine=cosine)
            result.append(dict(samples=samples, norms=norms, comparisons=comparisons,
                               weighted={k: v.detach().item() for k, v in losses.items()},
                               unweighted_kd=dict(obj=2 * losses['obj'].detach().item(),
                                                  cls=0.5 * losses['cls'].detach().item())))
            with torch.no_grad():
                for buffer, original in buffer_copies:
                    buffer.copy_(original)
    finally:
        with torch.no_grad():
            for buffer, original in buffer_copies:
                buffer.copy_(original)
        student.eval()
    return result
