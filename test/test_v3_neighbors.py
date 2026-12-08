"""同曲邻接必须有真实时轴证据，不能把连续编号误当无间隔。"""
from copy import deepcopy
import unittest
from preprocessing.neighbors import attach_neighbors


def row(uid, start=None, end=None, speaker=0, dataset='tone', source='song.wav', split='train'):
    return {'uid': uid, 'audio': uid+'.wav', 'dataset_name': dataset, 'split': split,
            'duration_seconds': 1., 'alignment': {'speaker_id': speaker},
            'source_record': {'source_audio': source, 'source_start_s': start,
                              'source_end_s': end, 'source_name': uid, 'group': 'song'}}


class NeighborsTests(unittest.TestCase):
    def test_measured_clock_sort_and_three_second_boundary(self):
        rows = [row('c', 6., 7.), row('a', 0., 1.), row('b', 3., 4.), row('d', 10.1, 11.1)]
        attach_neighbors(rows)
        self.assertEqual([r['source_record']['prev_uid'] for r in rows], ['b', None, 'a', None])

    def test_numbered_names_without_original_timing_never_fabricate_neighbors(self):
        rows = [row('song_001'), row('song_002')]
        attach_neighbors(rows)
        self.assertTrue(all(r['source_record']['prev_uid'] is None for r in rows))
        self.assertTrue(all(r['source_record']['source_start_s'] is None for r in rows))

    def test_speaker_tone_source_split_and_overlap_are_strict_boundaries(self):
        for delta in ({'speaker':1}, {'dataset':'other'}, {'source':'other.wav'}, {'split':'valid'}):
            with self.subTest(delta=delta):
                rows = [row('a', 0., 1.), row('b', 1., 2., **delta)]
                attach_neighbors(rows)
                self.assertIsNone(rows[1]['source_record']['prev_uid'])
        rows=[row('a', 0., 1.), row('b', .5, 1.5)]
        attach_neighbors(rows)
        self.assertIsNone(rows[1]['source_record']['prev_uid'])

    def test_filtered_auto_slice_does_not_reconnect_an_earlier_phrase(self):
        first, third = row('global:a', 0., 1.), row('global:c', 2., 3.)
        first['source_record']['auto_origin'] = {'uid':'a', 'prev_uid':None}
        third['source_record']['auto_origin'] = {'uid':'c', 'prev_uid':None}
        attach_neighbors([first,third])
        self.assertIsNone(third['source_record']['prev_uid'])
        third['source_record']['auto_origin']['prev_uid']='a'
        attach_neighbors([first,third])
        self.assertEqual(third['source_record']['prev_uid'],'global:a')

    def test_original_audio_duration_must_close_and_old_prev_cannot_survive(self):
        with self.assertRaisesRegex(ValueError, '闭合'):
            attach_neighbors([row('wrong', 0., 4.)])
        record=row('unknown');record['source_record']['prev_uid']='stale'
        attach_neighbors([record]);self.assertIsNone(record['source_record']['prev_uid'])

if __name__ == '__main__': unittest.main(verbosity=2)
