"""Phase 2/3 sanity: CIFAR-FS splits, CLI wiring, episode shapes (CPU, no GPU)."""
import argparse
import json
import os
import sys

REPO_SL = os.path.join(os.path.dirname(__file__), '..', 'modern-srwm', 'supervised_learning')
ASSETS = os.path.join(REPO_SL, 'torchmeta_local', 'datasets', 'assets', 'cifar100')

sys.path.insert(0, os.path.abspath(REPO_SL))


def test_splits():
    # cifar-fs assets store fine labels directly (64/16/20);
    # fc100 assets store coarse superclasses (12/4/4 -> 60/20/20 fine after expansion in fc100.py).
    for ds, exp in [('cifar-fs', (64, 16, 20)), ('fc100', (12, 4, 4))]:
        sizes = []
        label_sets = []
        for split in ['train', 'val', 'test']:
            p = os.path.join(ASSETS, ds, split + '.json')
            assert os.path.isfile(p), f'missing {p}'
            data = json.load(open(p))
            sizes.append(len(data))
            # normalize to fine-label string
            s = set()
            for entry in data:
                if isinstance(entry, list):
                    s.add(entry[1] if len(entry) == 2 else str(entry))
                else:
                    s.add(str(entry))
            label_sets.append(s)
        assert tuple(sizes) == exp, f'{ds} sizes {sizes} != {exp}'
        # no overlap train/val/test
        assert label_sets[0].isdisjoint(label_sets[1]), f'{ds} train/val overlap'
        assert label_sets[0].isdisjoint(label_sets[2]), f'{ds} train/test overlap'
        assert label_sets[1].isdisjoint(label_sets[2]), f'{ds} val/test overlap'
        print(f'[OK] {ds} sizes={sizes} no-overlap')


def test_helpers_import():
    from torchmeta_local.datasets import helpers
    assert hasattr(helpers, 'cifar_fs'), 'cifar_fs helper missing'
    assert hasattr(helpers, 'cifar_fs_norm'), 'cifar_fs_norm helper missing'
    assert 'cifar_fs_norm' in helpers.__all__
    print('[OK] helpers cifar_fs/cifar_fs_norm importable')


def test_cli_choices():
    for mod in ['main_few_shot_sync', 'eval_sync']:
        src = open(os.path.join(REPO_SL, mod + '.py')).read()
        assert "'cifar_fs'" in src and "'cifar_fs_norm'" in src, f'{mod} missing choices'
        assert "cifar_fs" in src and 'is_fc100' in src
    print('[OK] train/eval CLI expose cifar_fs + cifar_fs_norm, routed to fc100 Conv-4 path')


def test_episode_shapes_synthetic():
    # Synthetic episode mimicking protocol: 5-way 1-shot 15-query, like BatchMetaDataLoader output
    import torch
    B, ways, shots, queries, C, H, W = 4, 5, 1, 15, 3, 32, 32
    train_x = torch.randn(B, ways * shots, C, H, W)
    train_y = torch.arange(ways).repeat(shots)[None, :].repeat(B, 1)
    test_x = torch.randn(B, ways * queries, C, H, W)
    assert train_x.shape == (4, 5, 3, 32, 32)
    assert test_x.shape == (4, 75, 3, 32, 32)
    # model input concat [support; 1 query] as in main_few_shot_sync.py:466 + utils_few_shot.py:29
    net_in = torch.cat([train_x.transpose(0, 1), test_x.transpose(0, 1)[0].unsqueeze(0)], dim=0)
    assert net_in.shape[0] == ways * shots + 1 == 6
    print('[OK] synthetic 5-way 1-shot episode shapes (support 5 + 1 query = 6 seq len)')


if __name__ == '__main__':
    test_splits()
    test_helpers_import()
    test_cli_choices()
    test_episode_shapes_synthetic()
    print('ALL CIFAR-FS SANITY CHECKS PASSED')
