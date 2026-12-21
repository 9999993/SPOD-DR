"""Training entry and objectives for the three additional ablations."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/scripts'))
import training_pipeline


class ReadoutTrainingTests(unittest.TestCase):
    def test_each_readout_uses_own_run_and_main_training_chain(self):
        variants = {
            'NO_CROSS_VIEW_MEAN_CONSISTENCY': 'A',
            'NO_MEAN_CONSISTENCY_SOFTMAX_AVERAGE': 'B',
            'NO_BRANCH_MEAN_DISAGREEMENT': 'C',
        }
        for variant, arm in variants.items():
            with self.subTest(variant=variant):
                plan = training_pipeline.task_plan('ablation', 'B0', variant, None, None)
                self.assertEqual(plan['task'], 'B0__' + variant)
                self.assertEqual(plan['module_dir'], 'main')
                self.assertEqual(plan['m2_arm'], arm)

    def test_readout_variants_reject_sensitivity_parameters(self):
        with self.assertRaises(ValueError):
            training_pipeline.task_plan('ablation', 'B0',
                'NO_CROSS_VIEW_MEAN_CONSISTENCY', 0.1, None)

    def test_continuation_mean_weight_controls_only_mean_consistency(self):
        import math
        import torch
        sys.path.insert(0, str(ROOT / 'src/scripts/main/vendor/code'))
        from loss_reference import loss_parts
        lp = torch.full((1, 5), -math.log(5), dtype=torch.float64)
        labels = torch.tensor([2], dtype=torch.long)
        zero, one = torch.tensor([0.]), torch.tensor([1.])
        _, baseline, _ = loss_parts('C2_SUM', lp, lp, labels, zero, one, zero, zero)
        _, ablated, _ = loss_parts('C2_SUM', lp, lp, labels, zero, one, zero, zero,
                                   mean_weight=0.0)
        self.assertAlmostEqual(float(baseline - ablated), 0.1, places=8)

    def test_parent_mean_consistency_is_removed_for_selected_variant(self):
        import math
        import torch
        sys.path.insert(0, str(ROOT / 'src/scripts/main/vendor/code'))
        from parent_objectives import losses
        lp = torch.full((1, 5), -math.log(5), dtype=torch.float64)
        a = {'logp': lp, 'mu': torch.tensor([0.]), 'historical_grade_probs': lp.exp()}
        b = {**a, 'mu': torch.tensor([1.])}
        class LossStub:
            P4_LOSS_WEIGHTS = {'severity': 0.1}
            def p4_loss(self, arm, a, grade, sources, b, loss_weights_override=None):
                weights = loss_weights_override or self.P4_LOSS_WEIGHTS
                return weights['severity'] * (a['severity_score'] - b['severity_score']).abs().mean(), {}, {}
        model = SimpleNamespace(full=True, parent_new=True, arm='C2', m2_arm='A')
        loss, _, _ = losses(model, a, b, torch.tensor([2]), ['source'], LossStub())
        self.assertEqual(float(loss), 0.0)
        model.m2_arm = 'C'
        loss, _, _ = losses(model, a, b, torch.tensor([2]), ['source'], LossStub())
        self.assertAlmostEqual(float(loss), 0.1, places=7)

    def test_softmax_training_objective_works_in_both_stages(self):
        import torch
        sys.path.insert(0, str(ROOT / 'src/scripts/main/vendor/code'))
        from parent_objectives import losses as parent_losses
        from objectives import losses as continuation_losses
        logits = torch.tensor([[0.1, -0.2, 0.3, 0.4, -0.5]], requires_grad=True)
        logp = torch.log_softmax(logits.double(), dim=1)
        output = {'logp': logp}
        class LossStub:
            def p4_loss(self, arm, values, grade, sources, view):
                zero = values['grade_probs'].sum() * 0
                return zero, {'ord': zero, 'style': zero}, {}
        model = SimpleNamespace(full=True, parent_new=True, arm='C2', m2_arm='B')
        y = torch.tensor([2])
        parent_main, parent_aux, _ = parent_losses(model, output, output, y, ['source'], LossStub())
        model.parent_new = False
        continuation_main, continuation_aux, _ = continuation_losses(model, output, output, y, ['source'], LossStub())
        self.assertTrue(torch.allclose(parent_main + parent_aux, continuation_main + continuation_aux))
        (continuation_main + continuation_aux).backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_evaluation_of_readout_variant_uses_main_selection_chain(self):
        plan = training_pipeline.task_plan('ablation', 'B0',
            'NO_CROSS_VIEW_MEAN_CONSISTENCY', None, None)
        calls = []
        worker = SimpleNamespace()
        runtime = SimpleNamespace(ROOT=Path('/run'), taskdir=lambda b: Path('/run/checkpoints') / b)
        infer = SimpleNamespace(run=lambda b, path, roles, dest: calls.append(('infer', roles[0], str(dest))))
        controller = SimpleNamespace(choose=lambda b: calls.append(('choose', b)))
        finish = SimpleNamespace(finish=lambda b: calls.append(('finish', b)))
        modules = {'worker': worker, 'runtime': runtime, 'infer': infer,
                   'controller': controller, 'finish_chain': finish}
        with patch.dict('os.environ', {'SPOD_RUN_DIR': '/run'}), \
             patch.object(training_pipeline, 'read', return_value={'status': 'PASS'}), \
             patch.object(training_pipeline.importlib, 'import_module', side_effect=modules.__getitem__):
            training_pipeline.execute(plan, 'evaluate')
        self.assertEqual([x[0] for x in calls], ['infer', 'infer', 'choose', 'finish'])
        self.assertTrue(all('predictions' in x[2] for x in calls[:2]))


if __name__ == '__main__':
    unittest.main()
