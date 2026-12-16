"""用真实事件与 TensorBoard 的 HTTP 路由检验阶段分流和媒体读回。"""
import gc
import io
import json
from pathlib import Path
import tempfile
import unittest
import wave

import numpy as np
from PIL import Image
from tensorboard import assets, default
from torch.utils.tensorboard import SummaryWriter
from werkzeug.test import Client
from werkzeug.wrappers import Response

from scripts.tensorboard import live_reader_arguments, selected_run_assets, task_tensorboard


class TensorBoardRunTests(unittest.TestCase):
    def test_task_routes_and_media(self):
        # 预训练和精调刻意写相同步数，验证两阶段不会相互覆盖。
        with tempfile.TemporaryDirectory(dir='test') as name:
            root = Path(name)
            for task in ('variance', 'acoustic'):
                for stage, value in [('pretrain', 1.), ('finetune', 2.)]:
                    with SummaryWriter(str(root / task / stage / 'tensorboard')) as writer:
                        writer.add_scalar('train/loss/total', value, 4000)
                        tag = 'preview/sample_00/' + ('pitch' if task == 'variance' else 'mel')
                        writer.add_image(tag, np.full((1, 8, 12), value / 2, np.float32), 4000)
                        # 模拟早期 VAR 误写的参考音，只有 ACO 允许列出和下载音频。
                        writer.add_audio('preview/sample_00/gt', np.ones(640, np.float32) * .1,
                                         4000, sample_rate=16000)
                try:
                    self.check_service(root, has_acoustic=task == 'acoustic')
                finally:
                    # 在 Windows 释放官方读取器持有的文件句柄后再清理本轮事件。
                    gc.collect()

    def check_service(self, root, *, has_acoustic):
        provider, _ = selected_run_assets(assets.get_default_assets_zip_provider())
        board = task_tensorboard(plugins=default.get_plugins(), assets_zip_provider=provider,
                                 server_class=lambda app, flags: Client(app, Response))
        board.configure(argv=live_reader_arguments(['tensorboard', '--logdir', str(root),
                                                     '--reload_interval=0', '--reload_task=blocking']))
        client = board._make_server()

        def read(path, **params):
            response = client.get('/data/' + path, query_string=params)
            self.assertEqual(response.status_code, 200, path)
            return json.loads(response.data)

        expected_runs = ['ACO', 'VAR'] if has_acoustic else ['VAR']
        self.assertEqual(sorted(read('runs')), expected_runs)
        self.assertEqual(read('plugins_listing')['audio']['enabled'], has_acoustic)
        self.assertEqual(set(read('plugin/audio/tags')), {'ACO'} if has_acoustic else set())
        self.assertEqual(sorted(read('plugin/images/tags')), expected_runs)
        for run in expected_runs:
            for prefix, expected in [('', 1.), ('finetune/', 2.)]:
                points = read('plugin/scalars/scalars', run=run, tag=prefix + 'train/loss/total')
                self.assertEqual([point[1:] for point in points], [[4000, expected]])
                sample = prefix + 'preview/sample_00/'
                tag = sample + ('pitch' if run == 'VAR' else 'mel')
                image = read('plugin/images/images', run=run, tag=tag, sample=0)[0]
                raw = client.get('/data/plugin/images/individualImage?' + image['query'])
                with Image.open(io.BytesIO(raw.data)) as frame:
                    self.assertEqual(frame.size, (12, 8))
                    self.assertEqual(frame.convert('L').getpixel((0, 0)), int(255 * expected / 2))
                if run == 'ACO':
                    item = read('plugin/audio/audio', run=run, tag=sample + 'gt', sample=0)[0]
                    raw = client.get('/data/plugin/audio/individualAudio?' + item['query'])
                    with wave.open(io.BytesIO(raw.data)) as audio:
                        self.assertEqual((audio.getframerate(), audio.getnframes()), (16000, 640))
