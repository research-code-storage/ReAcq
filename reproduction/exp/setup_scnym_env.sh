#!/usr/bin/env bash
# Environment for the scNym baseline (exp/baseline_scnym.py, exp/check_scnym.py).
# scnym 0.3.2 pins torch 1.4 / numpy 1.18 (Python <= 3.8, no support for current GPUs), so its code is installed without
# its pinned dependencies on current PyTorch. Two patches, neither changes the algorithm:
#  (1) trainer.py: in current PyTorch a CPU tensor can no longer be indexed with a CUDA boolean mask; the two places that
#      select confident pseudo-labels move the mask to the tensor's device;
#  (2) dataprep.py LibrarySizeNormalize: when input dropout (augmentation) removes every detected gene of a cell, the row
#      sum is 0 and 0/0 gives NaN (training then stops with 'NaN loss'); such rows now stay zero. This occurs only for
#      cells with very few detected panel genes (PBMC reference: one cell with a single detected gene); for every other
#      task the row sum never reaches 0, so the patch leaves those runs unchanged.
set -euo pipefail
ENV=${1:-env_scnym}
python3 -m venv "$ENV"
"$ENV/bin/pip" install -q --upgrade pip
"$ENV/bin/pip" install -q torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
"$ENV/bin/pip" install -q "numpy<2.1" scanpy anndata configargparse tensorboard pyyaml requests tqdm
"$ENV/bin/pip" install -q --no-deps scnym==0.3.2
T=$("$ENV/bin/python" -c "import scnym, os; print(os.path.dirname(scnym.__file__))")
"$ENV/bin/python" - "$T" <<'EOF'
import sys, os
d = sys.argv[1]
p = os.path.join(d, 'dataprep.py'); s = open(p).read()
a = "        size = torch.sum(input_, dim=1).reshape(-1, 1)\n"
b = a + "        size = torch.where(size > 0, size, torch.ones_like(size))  # all-zero rows stay zero (avoid 0/0)\n"
if b not in s:
    assert s.count(a) == 1, a
    s = s.replace(a, b)
open(p, 'w').write(s)
p = os.path.join(d, 'trainer.py'); s = open(p).read()
for a, b in [("unlabeled_sample[k][pseudolabel_confidence]", "unlabeled_sample[k][pseudolabel_confidence.to(unlabeled_sample[k].device)]"),
             ("unlabeled_sample[k][~pseudolabel_confidence]", "unlabeled_sample[k][~pseudolabel_confidence.to(unlabeled_sample[k].device)]"),
             ("ux = ux[pseudolabel_confidence]", "ux = ux[pseudolabel_confidence.to(ux.device)]"),
             ("target_label = target_label[pseudolabel_confidence]", "target_label = target_label[pseudolabel_confidence.to(target_label.device)]")]:
    if b not in s:
        assert s.count(a) == 1, a
        s = s.replace(a, b)
open(p, 'w').write(s)
print('patched', p)
EOF
