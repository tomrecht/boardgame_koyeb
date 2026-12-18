"""Step 3 of ROADMAP D: the shipped net + the fitted outcome head as ONE ONNX
file with two outputs: 'value' (unchanged, so infer.js and every caller that
reads output 0 behave exactly as before) and 'outcome' (26 logits: margin
-12..+12, then 'a draw becomes callable').
    cd <train-features-v2 checkout> && GOAL_LAYOUT=sum7 \\
      python3 <this file> <net.pt> <head.pt> out.onnx
Verifies the value output against the plain net and the outcome output against
the head applied to the trunk, on random positions, before writing."""
import os, sys
sys.path.insert(0, os.getcwd())
import torch, torch.nn as nn
import onnx_export as OX
from network import load_model
from network import BoardEncoder


class _TwoHead(OX._ExportGNN):
    def __init__(self, model, tile_edge_index, head, mu, sd):
        super().__init__(model, tile_edge_index)
        self.head = head
        self.register_buffer('mu', mu)
        self.register_buffer('sd', sd)
        self._grab = {}
        model.readout.register_forward_hook(lambda m, i, o: self._grab.__setitem__('x', i[0]))

    def forward(self, tile_feats, piece_feats, global_feats, p2t, t2p):
        v = super().forward(tile_feats, piece_feats, global_feats, p2t, t2p)
        x = self._grab['x']
        return v, self.head((x - self.mu) / self.sd)


def main(ckpt, headp, out):
    model = load_model(ckpt).cpu().eval()
    h = torch.load(headp)
    H = h['hidden']
    D = h['mu'].shape[0]
    head = nn.Sequential(nn.Linear(D, H), nn.ReLU(), nn.Linear(H, 26)) if H else nn.Linear(D, 26)
    head.load_state_dict(h['head']); head.eval()
    enc = BoardEncoder(features=getattr(model, 'features', 'v1'), afterstate=bool(getattr(model, 'afterstate', False)))
    w = _TwoHead(model, enc.tile_edge_index, head, h['mu'].float(), h['sd'].float()).eval()
    sample = OX._batches(enc, sizes=(8,))[0]
    args = (sample['tile_feats'], sample['piece_feats'], sample['global_feats'],
            sample['piece_to_tile'], sample['tile_to_piece'])
    import inspect
    legacy = {'dynamo': False} if 'dynamo' in inspect.signature(torch.onnx.export).parameters else {}
    torch.onnx.export(w, args, out, **legacy,
                      input_names=['tile_feats', 'piece_feats', 'global_feats', 'piece_to_tile', 'tile_to_piece'],
                      output_names=['value', 'outcome'],
                      dynamic_axes={'tile_feats': {0: 'batch'}, 'piece_feats': {0: 'batch'},
                                    'global_feats': {0: 'batch'}, 'value': {0: 'batch'}, 'outcome': {0: 'batch'},
                                    'piece_to_tile': {1: 'p2t_edges'}, 'tile_to_piece': {1: 't2p_edges'}},
                      opset_version=17, do_constant_folding=True)
    import onnxruntime as ort, numpy as np
    s = ort.InferenceSession(out)
    worst_v = worst_o = 0.0
    for b in OX._batches(enc, sizes=(1, 17, 64)):
        feeds = {k: b[k].numpy() for k in ('tile_feats', 'piece_feats', 'global_feats')}
        feeds['piece_to_tile'] = b['piece_to_tile'].numpy(); feeds['tile_to_piece'] = b['tile_to_piece'].numpy()
        ov, oo = s.run(None, feeds)
        with torch.no_grad():
            pv = model(b)
            tv, to = w(*(b[k] for k in ('tile_feats', 'piece_feats', 'global_feats', 'piece_to_tile', 'tile_to_piece')))
        worst_v = max(worst_v, float(np.abs(ov - tv.numpy()).max()), float(np.abs(ov - pv.numpy()).max()))
        worst_o = max(worst_o, float(np.abs(oo - to.numpy()).max()))
    print(f'wrote {out}: value max diff {worst_v:.2e}, outcome max diff {worst_o:.2e}')
    assert worst_v < 1e-4 and worst_o < 1e-3


if __name__ == '__main__':
    main(*sys.argv[1:4])
