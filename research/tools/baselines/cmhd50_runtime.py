"""Our explicit LR path for CMHD's reported endpoints; not a published schedule."""
import math
from mmengine.hooks import Hook
from mmengine.registry import HOOKS

def lr_at(step):
    assert 0 <= step < 26300
    return .0000625 + (.00125-.0000625) * (1+math.cos(math.pi*step/26299))/2

@HOOKS.register_module()
class CMHD50LearningRateHook(Hook):
    priority = 5

    def before_train_iter(self, runner, batch_idx, data_batch=None):
        value=lr_at(runner.iter)
        for group in runner.optim_wrapper.optimizer.param_groups:
            group['lr']=value

    def after_train(self, runner):
        assert runner.iter==26300
        assert all(abs(g['lr']-.0000625)<1e-14 for g in runner.optim_wrapper.optimizer.param_groups)
