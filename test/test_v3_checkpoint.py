"""v3检查点隔离、原子索引、RNG和两任务同保留策略。"""
import json
from pathlib import Path
import tempfile
import unittest
import torch
from utils.checkpoint import (CheckpointError,CheckpointManager,read_checkpoint,
    capture_rng_state,restore_rng_state)


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        Path('artifacts/test').mkdir(parents=True,exist_ok=True)
        self.folder=tempfile.TemporaryDirectory(prefix='checkpoint_',dir='artifacts/test')
        self.root=Path(self.folder.name).resolve().relative_to(Path.cwd().resolve())
    def tearDown(self):self.folder.cleanup()
    def payload(self,step):
        return {'schema_version':3,'interface':'chaosinger.v3.checkpoint.v1','step':step,
            'model':{'_chaosinger_contract_revision':torch.tensor(3),'weight':torch.ones(2)}}
    def test_reject_v2_and_missing_buffer(self):
        path=self.root/'old.pt';torch.save({'schema_version':2,'step':1},path)
        with self.assertRaises(CheckpointError):read_checkpoint(path)
        payload=self.payload(1);payload['model'].pop('_chaosinger_contract_revision');torch.save(payload,path)
        with self.assertRaises(CheckpointError):read_checkpoint(path)
    def test_retention_and_integrity(self):
        manager=CheckpointManager(self.root)
        for step in (10000,11000,12000,13000,14000,15000,16000,17000):manager.save(self.payload(step))
        steps={int(p.name.split('_')[1]) for p in self.root.glob('*.pt')}
        self.assertEqual(steps,{10000,13000,14000,15000,16000,17000})
        index=self.root/'latest.json';self.assertEqual(read_checkpoint(index)['step'],17000)
        info=json.loads(index.read_text());path=self.root/info['checkpoint']
        path.write_bytes(path.read_bytes()+b'corrupt')
        with self.assertRaises(CheckpointError):read_checkpoint(index)
    def test_rng_restore(self):
        state=capture_rng_state();a=torch.rand(7);restore_rng_state(state)
        torch.testing.assert_close(a,torch.rand(7),rtol=0,atol=0)


if __name__=='__main__':unittest.main()
