"""Freeze reproducible image splits while keeping audited view groups together."""
from pathlib import Path
from collections import Counter, defaultdict
import csv
import hashlib
import json
import random

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261214

rows = list(csv.DictReader((ROOT / 'data/cha355/audited_sources.csv').open()))
groups = defaultdict(list)
for r in rows:
    groups[r['group']].append(r)
rng = random.Random(SEED)
# Five distinct, positive, non-duplicated view groups held out for app examples.
# They are unused corpus samples, not new wells/external validation.
eligible = sorted(g for g, rr in groups.items()
                  if len(rr) == 1 and int(rr[0]['positive_pixels']) > 0)
rng.shuffle(eligible)
new = set(eligible[:5])
remaining = [g for g in sorted(groups) if g not in new]

# Assign complete groups. Select a deterministic random partition whose sample
# counts are exactly 245/52/53 and whose positive counts are near 70/15/15.
# This uses only source labels/counts, never model predictions or test metrics.
paired = [g for g in remaining if len(groups[g]) == 2]
single = [g for g in remaining if len(groups[g]) == 1]
assert len(paired) == 26 and len(single) == 298
positive_total = sum(int(r['positive_pixels']) > 0 for g in remaining for r in groups[g])
best = None
for _ in range(2000):
    pp, ss = paired.copy(), single.copy()
    rng.shuffle(pp)
    rng.shuffle(ss)
    partition = {
        'train': pp[:18] + ss[:209],
        'val': pp[18:22] + ss[209:253],
        'test': pp[22:] + ss[253:],
    }
    cost = sum((sum(int(r['positive_pixels']) > 0 for g in partition[s] for r in groups[g])
                - positive_total * ratio) ** 2
               for s, ratio in [('train', .7), ('val', .15), ('test', .15)])
    if best is None or cost < best[0]:
        best = cost, partition
partition = best[1]
partition['new'] = sorted(new)
assign = {g: s for s, gg in partition.items() for g in gg}
for r in rows:
    r['split'] = assign[r['group']]
cols = ['id', 'image', 'mask', 'group', 'split', 'width', 'height',
        'positive_pixels', 'total_pixels', 'image_sha256',
        'source_mask_sha256', 'binary_mask_sha256']
manifest = ROOT / 'data/manifest.csv'
with manifest.open('w', newline='') as out:
    w = csv.DictWriter(out, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)
audit = json.loads((ROOT / 'research/cha355_audit.json').read_text())
stats = {}
for s in ['train', 'val', 'test', 'new']:
    rr = [r for r in rows if r['split'] == s]
    stats[s] = {'images': len(rr), 'groups': len(set(r['group'] for r in rr)),
                'positive_images': sum(int(r['positive_pixels']) > 0 for r in rr),
                'positive_pixels': sum(int(r['positive_pixels']) for r in rr),
                'total_pixels': sum(int(r['total_pixels']) for r in rr)}
meta = {
    'name': 'CHA355 binary fracture segmentation (author-released real core images)',
    'source_url': 'https://github.com/zyng886/MFAPNet',
    'download_url': 'https://raw.githubusercontent.com/zyng886/MFAPNet/main/CHA355.rar',
    'paper_url': 'https://www.frontiersin.org/journals/earth-science/articles/10.3389/feart.2023.1331391/full',
    'paper_doi': '10.3389/feart.2023.1331391',
    'archive_sha256': audit['archive_sha256'],
    'manifest_sha256': hashlib.sha256(manifest.read_bytes()).hexdigest(),
    'raw_pairs': 355, 'positive_images': 140,
    'target': 'Union of open and filled fractures; holes/algae/background are negative.',
    'rgb_positive_colors': [[255, 0, 0], [255, 255, 0]],
    'numeric_class_ids_are_inconsistent': True,
    'split_seed': SEED, 'split_counts': stats,
    'main_split_percentages': {s: stats[s]['images']/350*100 for s in ['train', 'val', 'test']},
    'new_example_ids': sorted(r['id'] for r in rows if r['split'] == 'new'),
    'provenance': audit['grouping_limit'],
    'split_method': 'Exact decoded-image hashes plus geometric visual-overlap grouping; deterministic label-stratified group allocation. Five positive singleton view groups reserved for app examples before splitting 350 main images into 245/52/53.',
    'official_split_status': audit['official_split'],
    'license_status': 'The author repository calls CHA355 a public dataset and the article links it as the data release. No separate dataset/repository license is supplied. The article is CC BY; that is not asserted as a dataset license. Raw source images are excluded from the public project repository and demo; fetch from the original author URL for research.',
    'limitations': [
        'No original borehole/depth IDs in the release, so independent-well generalization cannot be established.',
        'SIFT grouping detects overlapping/repeated views but cannot discover all non-overlapping views from the same core.',
        'Five reserved new examples come from the same published corpus; they are not independent external data.',
        'Binary adaptation differs from the paper\'s multiclass task; published multiclass metrics are not directly comparable.',
        'Image dimensions in the archive vary; 269 images are 1024x1024 and 86 have other square resolutions.',
    ],
}
(ROOT / 'data/dataset_metadata.json').write_text(json.dumps(meta, indent=2))
(ROOT / 'research/split_audit.json').write_text(json.dumps({'seed': SEED, 'partition': partition, 'counts': stats, 'manifest_sha256': meta['manifest_sha256']}, indent=2))
print(json.dumps(meta, indent=2))
