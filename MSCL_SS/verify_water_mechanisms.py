"""Focused structural checks for the reviewer ablation suite (no test evaluation)."""
import importlib.util
import torch
import run_water_mechanism_suite as s

torch.set_num_threads(1)
ds,info,rec,_=s.data(42)
x=torch.stack([ds[0][i][0] for i in [0,100,300,600]])
path=s.V1/'full/full/model.pt'
ck=torch.load(path,weights_only=True,map_location='cpu')
net=s.MultiScaleSegmentTransformer(**ck['model_config']).eval()
net.load_state_dict(ck['state_dict'])
spec=importlib.util.spec_from_file_location('original_multiscale',s.ROOT/'outputs/segment_contrast/multiscale_model.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
reference=old.MultiScaleSegmentTransformer(**ck['model_config']).eval();reference.load_state_dict(ck['state_dict'])
with torch.no_grad():
    a=net(x);b=reference(x)
    torch.testing.assert_close(a['prediction'],b['prediction'],rtol=0,atol=0)
    torch.testing.assert_close(a['window_feature'],b['window_feature'],rtol=0,atol=0)
    equal=net(x,adaptive=False)['scale_lengths']
    target=x.new_tensor(net.scales)[None,:,None].expand_as(equal)/3
    torch.testing.assert_close(equal,target)
    assert a['history_correction'].abs().max()<=net.history_correction_limit
    direct=s.MultiScaleSegmentTransformer(**ck['model_config'],residual_fusion='direct').eval()
    direct.load_state_dict(ck['state_dict']);d=direct(x)
    raw=direct.history_residual(d['window_feature']).squeeze(-1)
    torch.testing.assert_close(d['prediction'],d['anchor_prediction']+raw)
    uniform=s.MultiScaleSegmentTransformer(**ck['model_config'],scale_fusion='uniform').eval()
    uniform.load_state_dict(ck['state_dict']);u=uniform(x)
    torch.testing.assert_close(u['scale_weights'],torch.full_like(u['scale_weights'],1/3))
joint=s.MultiScaleSegmentTransformer(**ck['model_config'],trainable_anchor=True).eval()
joint.load_state_dict(ck['state_dict']);joint(x)['prediction'].sum().backward()
assert any(p.grad is not None and p.grad.abs().max()>0 for p in joint.current_anchor.parameters())
assert not any(p.requires_grad for p in net.current_anchor.parameters())
for group in s.GROUPS:
    for stage in ['history','joint']:
        c=s.config(42,group,stage,True)
        done=s.read(s.Path(c['out'])/'done.json')
        assert s.sha(done['checkpoint'])==done['sha256']
        assert done['final_epoch_verified']
s.save(s.OUT/'structural_verification.json',dict(
    legacy_frozen_predictions_bitwise_identical=True,
    fixed_segmentation_equals_scale_length_over_three=True,
    uniform_scale_weights_verified=True,bounded_and_direct_formulas_verified=True,
    anchor_gradient_only_in_joint_stage=True,smoke_groups=11,smoke_stages=22,
    data_used='Four training windows only; no test result used for checks'))
print('ALL STRUCTURAL CHECKS PASSED')
