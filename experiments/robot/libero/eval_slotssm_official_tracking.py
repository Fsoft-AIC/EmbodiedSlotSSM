"""Output-only full-rollout diagnostics around the existing official adapter.

Reuse the ordinary action query, inspect its existing slots/latent state, then
save boxes, masks, identities, and temporal decoding per frame. Episode-end
aggregation aligns decoded offsets with ground truth at the real target frame.
"""

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

# Keep CLI discovery usable before installing the GPU stack.
if __name__ == "__main__" and any(flag in sys.argv for flag in ("-h", "--help")):
    from experiments.robot.libero.eval_slotssm_official import main
    main()

import h5py
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment
import torch

from experiments.robot.libero import eval_slotssm_official as official_driver
from experiments.robot.libero.grounding_metrics import measure, summarize, box_iou


class TrackingAdapter(official_driver.OfficialPolicyAdapter):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.diagnostic_file = None
        self.fusion_last = None

    def get_model(self, cfg):
        model = super().get_model(cfg)
        # Observe the existing fusion output without an extra model/action query.
        def observe_fusion(module, inputs, output):
            self.fusion_last = output[:, -1].detach()
        self.fusion_hook = model.object_centric_pre_ssm_fusion.register_forward_hook(observe_fusion)
        self.metadata['tracking_diagnostics'] = dict(
            version='official_full_rollout_tracking_v1', observation_timing='before action, after official recorder update',
            current_boxes='all frames, all 16 slots, normalized cx/cy/w/h/objectness',
            masks='all frames, 64x64 binary masks packed along width; probability threshold 0.5',
            ground_truth='official recorder object boxes and simulator segmentation, same pixel orientation',
            matching=dict(objectness=.5, box_iou=.5, mask_iou=.3),
            recurrence='unchanged official causal sliding window',
            decoder='extra read-only heads on the last existing SSM state; no extra SSM or action query',
            temporal_offsets=list(range(-self.args.bwd_steps, 0))+list(range(1, self.args.fwd_steps+1)),
            temporal_scoring='anchor-matched physical object versus GT at the true target rollout frame; out-of-range targets excluded',
            actions='base adapter action computed first; diagnostic operations must preserve CPU/CUDA RNG state')
        official_driver.atomic_json(self.args.output_dir/'protocol.json', self.metadata)
        return model

    def reset_binding(self):
        super().reset_binding()
        if self.diagnostic_file is not None:
            self.diagnostic_file.close()
            self.diagnostic_file = None
        self.diagnostic_frames = 0
        self.counts = {}
        self.previous = {}
        self.per_object = {}
        self.fusion_last = None
        self.rng_checked = False
        self.ground_truth_history = []
        self.offsets = list(range(-self.args.bwd_steps,0))+list(range(1,self.args.fwd_steps+1))

    def get_normalized_actions(self, model, batch, outputs, device_id):
        action = super().get_normalized_actions(model, batch, outputs, device_id)
        frames = len(getattr(self.recorder,'agentview_boxes',[]))
        if frames:
            # Keep the executed action path completely unchanged. Diagnostics read
            # the existing raw slots, SSM state and observed fusion output.
            cpu_rng = torch.random.get_rng_state() if not self.rng_checked else None
            cuda_rng = torch.cuda.get_rng_state() if not self.rng_checked else None
            saved_action = action.detach().clone() if not self.rng_checked else None
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                self.record_diagnostics(model, outputs, action)
            if not self.rng_checked:
                if not torch.equal(cpu_rng, torch.random.get_rng_state()) or not torch.equal(cuda_rng, torch.cuda.get_rng_state()):
                    raise RuntimeError('Diagnostic computation changed RNG state')
                if not torch.equal(saved_action, action):
                    raise RuntimeError('Diagnostic computation mutated the action')
                self.rng_checked = True
        return action

    def open_diagnostics(self):
        directory = self.args.output_dir/'tracking'/self.task.name
        directory.mkdir(parents=True, exist_ok=True)
        self.diagnostic_path = directory/f'{self.demo_key}.h5'
        file = h5py.File(self.diagnostic_path,'w')
        budget = self.demo_budgets[self.demo_key]
        self.labels = [self.recorder.remapper[noun] for noun in self.recorder.nouns]
        self.label_index = {name:index for index,name in enumerate(self.labels)}
        file.attrs['object_labels_json'] = json.dumps(self.labels)
        file.attrs['temporal_offsets_json'] = json.dumps(self.offsets)
        file.attrs['bbox_format'] = 'normalized cx,cy,w,h,objectness'
        file.attrs['mask_packbits_axis'] = -1
        file.attrs['mask_shape_before_packbits'] = [16,64,64]
        shapes = dict(boxes=(16,5), decoded_boxes=(len(self.offsets),16,5),
                      masks_packbits=(16,64,8), gt_boxes=(len(self.labels),5),
                      gt_segmentation=(64,64), matched_slots=(len(self.labels),),
                      matched_ious=(len(self.labels),), normalized_actions=(7,))
        for name,shape in shapes.items():
            dtype = np.uint8 if name in ('masks_packbits','gt_segmentation') else np.int16 if name=='matched_slots' else np.float16 if name=='decoded_boxes' else np.float32
            file.create_dataset(name,shape=(budget,*shape),dtype=dtype,
                                chunks=(min(16,budget),*shape),compression='lzf')
        self.diagnostic_file = file

    def record_diagnostics(self, model, outputs, action):
        if self.diagnostic_file is None:
            self.open_diagnostics()
        frame = self.diagnostic_frames
        assert frame == len(self.recorder.agentview_boxes)-1
        truth = self.recorder.agentview_boxes[-1]
        segmentation = np.asarray(Image.fromarray(self.recorder.agentview_segs[-1]).resize(
            (64,64),Image.Resampling.NEAREST))
        boxes = outputs['bboxes'][0,-1].float().cpu().numpy()
        masks = model.object_centric_mask_head(outputs['visual_tokens'][:,-1]).sigmoid()[0].float().cpu().numpy()
        raw = outputs['visual_tokens'][:,-1]
        fused = raw+self.fusion_last
        latent = outputs['latent_slots'][:,-1]
        # Decode offsets from the already computed current state. These heads
        # describe past/future targets without advancing the temporal model.
        tokens = model.object_centric_latent_decoder(torch.cat([latent,fused],dim=-1))
        tokens = tokens.reshape(1,16,len(self.offsets),512)
        decoded = model.object_centric_bbox_head(tokens).sigmoid()[0].permute(1,0,2).float().cpu().numpy()
        counts, current = measure(boxes,masks,truth,segmentation,self.previous)
        for name,value in counts.items():
            self.counts[name] = self.counts.get(name,0)+value
        gt_boxes = np.zeros((len(self.labels),5),np.float32)
        matched_slots = np.full(len(self.labels),-1,np.int16)
        matched_ious = np.zeros(len(self.labels),np.float32)
        for name,datum in truth.items():
            label = self.label_index[name]
            x,y,w,h = datum[1]
            gt_boxes[label] = [x+w/2,y+h/2,w,h,1]
            stats = self.per_object.setdefault(name,dict(visible_frames=0,matched_frames=0,box_iou_sum=0.,
                                                         tracking_transitions=0,tracking_id_switches=0))
            stats['visible_frames'] += 1
            if name in current:
                matched_slots[label] = current[name]['slot']
                matched_ious[label] = current[name]['iou']
                stats['matched_frames'] += 1
                stats['box_iou_sum'] += current[name]['iou']
                if name in self.previous:
                    stats['tracking_transitions'] += 1
                    stats['tracking_id_switches'] += self.previous[name]['slot']!=current[name]['slot']
        values = dict(boxes=boxes,decoded_boxes=decoded.astype(np.float16),
                      masks_packbits=np.packbits(masks>=.5,axis=-1),gt_boxes=gt_boxes,
                      gt_segmentation=segmentation,matched_slots=matched_slots,
                      matched_ious=matched_ious,normalized_actions=action.detach().float().cpu().numpy().reshape(7))
        for name,value in values.items():
            self.diagnostic_file[name][frame] = value
        self.previous = current
        self.diagnostic_frames += 1
        self.diagnostic_file.attrs['completed_frames'] = self.diagnostic_frames
        if self.diagnostic_frames%25==0:
            self.diagnostic_file.flush()

    def finish_diagnostics(self):
        file = self.diagnostic_file
        count = self.diagnostic_frames
        assert count == self.demo_budgets[self.demo_key]
        gt = file['gt_boxes'][:count]
        slots = file['matched_slots'][:count]
        current_ious = file['matched_ious'][:count]
        predictions = file['decoded_boxes'][:count].astype(np.float32)
        temporal = []
        for position,offset in enumerate(self.offsets):
            # Keep the anchor's matched physical object identity; score against
            # that object's box at anchor+offset, not against its current box.
            pairs=valid_objects=0
            iou_sum=0.
            for anchor in range(count):
                target=anchor+offset
                if not 0<=target<count:
                    continue
                pairs+=1
                eligible=np.flatnonzero((slots[anchor]>=0)&(gt[target,:,4]>.5))
                if not len(eligible):continue
                predicted=predictions[anchor,position,slots[anchor,eligible]]
                target_boxes=gt[target,eligible]
                ious=np.diag(box_iou(predicted,target_boxes))
                ious=np.where(predicted[:,4]>=.5,ious,0)
                iou_sum+=float(ious.sum())
                valid_objects+=len(eligible)
            temporal.append(dict(offset=offset,eligible_frame_pairs=pairs,eligible_anchor_object_pairs=valid_objects,
                                 anchor_identity_iou=iou_sum/valid_objects if valid_objects else None))
        # This episode-level identity match differs from adjacent-frame switches.
        confusion=np.zeros((len(self.labels),16),np.int64)
        for label in range(len(self.labels)):
            matched=slots[:,label]
            confusion[label]=np.bincount(matched[matched>=0],minlength=16)
        rows,cols=linear_sum_assignment(-confusion)
        id_true=int(confusion[rows,cols].sum())
        identity_denominator=self.counts['gt_objects']+self.counts['predictions']
        summary=dict(**summarize(self.counts),frames=count,
                     global_slot_identity_f1=2*id_true/identity_denominator if identity_denominator else None,
                     global_slot_identity_true_positives=id_true,
                     identity_definition='One global GT-object-to-slot Hungarian match maximizing spatially valid frame associations; 2*IDTP/(GT instances + emitted detections).',
                     temporal_box_metrics=temporal,per_object=self.per_object,
                     raw_path=str(self.diagnostic_path),rng_state_preserved=self.rng_checked)
        file.attrs['complete'] = True
        file.attrs['metrics_json'] = json.dumps(summary)
        file.flush()
        file.close()
        self.diagnostic_file=None
        official_driver.atomic_json(self.diagnostic_path.with_suffix('.json'),summary)
        return summary

    def save_video_and_result(self,*args,**kwargs):
        # Finish HDF5 first, then attach its summary to the ordinary episode row.
        diagnostic=self.finish_diagnostics()
        result=super().save_video_and_result(*args,**kwargs)
        row=self.episodes[self.task.name][self.demo_key]
        row['tracking_diagnostics']=diagnostic
        official_driver.atomic_json(self.args.output_dir/f'results_{self.args.eval_mode}.json',
            {**self.metadata,'task_results':self.episodes,'summary':official_driver.result_summary(self.episodes)})
        self.publish('running',task=self.task.name,demo=self.demo_key,
                     tracking_frames=diagnostic['frames'],tracking_recall=diagnostic['recall'])
        return result


if __name__=='__main__':
    official_driver.OfficialPolicyAdapter=TrackingAdapter
    official_driver.main()
