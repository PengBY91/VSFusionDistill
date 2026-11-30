"""Pilot Top-1 KD with the sonar response selected inside the annotated target."""

from argparse import ArgumentParser
import json
from pathlib import Path

import torch

import run_sonar_label_budget as budget
from rank_kd_runtime import RankKDHook


class GroundTruthStudentQuery(RankKDHook):
    preflight_counts = None

    def kd_detection(self, model, original_loss, inputs, samples, diagnostic=False):
        assert not diagnostic and inputs['camera'] is None
        head = model.uncoupled_sonar_head
        captured = []
        handle = head.register_forward_hook(lambda module, args, result: captured.append(result))
        try:
            losses = original_loss(inputs, samples)
        finally:
            handle.remove()
        (classes, _, objects), = captured
        instances = samples['sonar']
        object_logits = torch.cat([obj.flatten(1) for obj in objects], dim=1)
        class_logits = torch.cat([cls.flatten(2) for cls in classes], dim=2)
        priors = torch.cat(head.prior_generator.grid_priors(
            [obj.shape[-2:] for obj in objects], dtype=object_logits.dtype,
            device=object_logits.device, with_stride=True))
        grid = priors[:, :2] + .5 * priors[:, 2:]
        limits = object_logits.new_tensor([sample.img_shape for sample in instances])
        valid = (grid[None] < limits[:, None, [1, 0]]).all(dim=-1)
        boxes = torch.cat([sample.gt_instances.bboxes for sample in instances])
        assert len(boxes) == len(instances)
        inside = valid & ((grid[None] >= boxes[:, None, :2]) &
                          (grid[None] < boxes[:, None, 2:])).all(dim=-1)
        rank = object_logits.detach()
        candidate = rank.masked_fill(~inside, -torch.inf).argmax(dim=1)
        center = .5 * (boxes[:, :2] + boxes[:, 2:])
        distance = (grid[None] - center[:, None]).square().sum(dim=-1)
        fallback = distance.masked_fill(~valid, torch.inf).argmin(dim=1)
        index = torch.where(inside.any(dim=1), candidate, fallback)
        row = torch.arange(len(instances), device=index.device)
        if self.preflight_counts is not None:
            global_index = rank.masked_fill(~valid, -torch.inf).argmax(dim=1)
            self.preflight_counts.append(dict(
                count=len(instances), globally_selected_inside=int(inside[row, global_index].sum()),
                newly_selected_inside=int(inside[row, index].sum())))
        return losses, (object_logits[row, index], class_logits.transpose(1, 2)[row, index])


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    for name in ('data', 'repo', 'schedule', 'checkpoint', 'output', 'teacher', 'teacher-config'):
        parser.add_argument(f'--{name}', required=True, type=lambda p: Path(p).resolve())
    parser.add_argument('--preflight', type=lambda p: Path(p).resolve())
    args = parser.parse_args()
    args.group = 'b'
    args.budget = 1800
    args.gpu = 'NVIDIA GeForce RTX 5060 Ti'
    args.pilot_epochs = 2
    args.component = 'both'
    budget.RankKDHook = GroundTruthStudentQuery
    if args.preflight is None:
        GroundTruthStudentQuery.preflight_counts = []
    else:
        existing = args.preflight / 'query-identity.json'
        assert budget.read(existing)['source_sha256'] == budget.sha(Path(__file__))
    budget.execute(args)
    with (args.output / 'query-identity.json').open('x', encoding='utf-8') as output:
        json.dump(dict(source_sha256=budget.sha(Path(__file__)), query='sonar_gt_grid_center',
                       preflight_counts=GroundTruthStudentQuery.preflight_counts), output, indent=2)
        output.write('\n')
