"""Dense same-modality YOLOX response distillation for matching FPN grids."""

import torch
from mmengine.hooks import Hook
from torch.nn import functional as F


def response_losses(student, teacher):
    student_cls, student_box, student_obj = student
    teacher_cls, teacher_box, teacher_obj = teacher
    assert all(len(maps) == 3 for maps in (*student, *teacher))
    boxes, objects, classes = [], [], []
    for sc, sb, so, tc, tb, to in zip(student_cls, student_box, student_obj,
                                      teacher_cls, teacher_box, teacher_obj, strict=True):
        assert sc.shape == tc.shape and sb.shape == tb.shape and so.shape == to.shape
        boxes.append(F.mse_loss(sb, tb))
        objects.append(F.binary_cross_entropy_with_logits(so, to.sigmoid()))
        classes.append(F.kl_div(sc.log_softmax(dim=1), tc.softmax(dim=1), reduction='none').sum(dim=1).mean())
    return {f'kd/loss_{name}': .5 * torch.stack(levels).mean()
            for name, levels in (('bbox', boxes), ('obj', objects), ('cls', classes))}


class SonarResponseKDHook(Hook):
    def __init__(self, teacher):
        self.teacher = teacher

    def detection_with_kd(self, model, original_loss, inputs, samples):
        assert inputs['camera'] is None and not self.teacher.training
        captured = []
        handle = model.uncoupled_sonar_head.register_forward_hook(
            lambda _module, _inputs, outputs: captured.append(outputs))
        try:
            detection = original_loss(inputs, samples)
        finally:
            handle.remove()
        assert len(captured) == 1
        with torch.no_grad():
            features = self.teacher.extract_sonar_feat(inputs['sonar'])
            targets = self.teacher.uncoupled_sonar_head(features)
        return detection, response_losses(captured[0], targets)

    def before_train(self, runner):
        model = runner.model
        original = model.loss

        def loss(inputs, samples):
            detection, soft = self.detection_with_kd(model, original, inputs, samples)
            return {**detection, **soft}

        model.loss = loss
