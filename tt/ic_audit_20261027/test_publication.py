"""Exercise replacement/deletion safeguards on isolated temporary fixtures."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import rerun_selected as selected
import pipeline as core


class PublicationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='ic_publication_test_')
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.root = self.base/'tt'; self.root.mkdir()
        self.here = self.root/'audit'; self.here.mkdir()
        self.backups = self.here/'backups'; self.backups.mkdir()
        self.sim = 'Sim_0053'
        self.old = self.root/self.sim; self.old.mkdir()
        for name in selected.KEEP_OLD:
            (self.old/name).write_bytes(('old '+name).encode())
        for name in ['snapshots','subcat']:
            (self.old/name).mkdir();(self.old/name/'wrong_result').write_bytes(b'bad old output')
        (self.old/'subhalo_properties.hdf5').write_bytes(b'bad old catalog')
        (self.old/'tidal_fit_result.json').write_bytes(b'bad old derived cache')
        self.unrelated=self.root/'Sim_0000';self.unrelated.mkdir()
        (self.unrelated/'keep').write_bytes(b'unrelated result')
        self.stage=self.here/'stage';self.stage.mkdir()
        for name in ['ics.hdf5','subhalo_properties.hdf5','density_check.png','particles_raw.npy','params.json','tt.conf']:
            (self.stage/name).write_bytes(('verified new '+name).encode())
        (self.stage/'snapshots').mkdir();(self.stage/'snapshots/new_output').write_bytes(b'good output')
        (self.stage/'tt.runtime.conf').write_bytes(b'staging paths')
        self.plan={'original_inputs':{self.sim:{name:[(self.old/name).stat().st_size,(self.old/name).stat().st_mtime_ns]
                                              for name in ['ics.hdf5','params.json','param.txt','tt.conf']}},
                   'old_ic_sha256':{self.sim:core.digest(self.old/'ics.hdf5')}}
        self.verification={'new_ic_sha256':core.digest(self.stage/'ics.hdf5'),
                           'catalog_sha256':core.digest(self.stage/'subhalo_properties.hdf5')}
        self.patches=[patch.object(selected,'ROOT',self.root),patch.object(selected,'HERE',self.here),
                      patch.object(selected,'BACKUPS',self.backups),patch.object(core,'state'),
                      patch.object(core,'registry_status')]
        for p in self.patches:p.start();self.addCleanup(p.stop)

    def test_verified_result_replaces_old_and_retains_only_light_backups(self):
        with patch.object(selected,'verify_result',return_value=self.verification):
            selected.finish(self.sim,self.plan,self.stage)
        run=self.root/self.sim;backup=self.backups/self.sim
        self.assertEqual((run/'ics.hdf5').read_bytes(),b'verified new ics.hdf5')
        self.assertEqual((run/'snapshots/new_output').read_bytes(),b'good output')
        self.assertFalse((run/'tt.runtime.conf').exists())
        for original,bak in selected.BAK_NAMES.items():
            self.assertEqual((run/bak).read_bytes(),('old '+original).encode())
            self.assertEqual((backup/original).read_bytes(),(run/bak).read_bytes())
        for name in ['snapshots','subcat','subhalo_properties.hdf5','tidal_fit_result.json']:
            self.assertFalse((backup/name).exists())
        receipt=json.loads((backup/'cleanup_receipt.json').read_text())
        self.assertGreater(receipt['removed_bytes'],0)
        self.assertEqual((self.unrelated/'keep').read_bytes(),b'unrelated result')

    def test_failed_validation_leaves_original_outputs_untouched(self):
        with patch.object(selected,'verify_result',side_effect=RuntimeError('bad catalog')):
            with self.assertRaisesRegex(RuntimeError,'bad catalog'):
                selected.finish(self.sim,self.plan,self.stage)
        self.assertEqual((self.old/'snapshots/wrong_result').read_bytes(),b'bad old output')
        self.assertFalse((self.backups/self.sim).exists())
        self.assertTrue((self.stage/'ics.hdf5').exists())

    def test_changed_old_input_prevents_replacement(self):
        (self.old/'ics.hdf5').write_bytes(b'changed original IC')
        with patch.object(selected,'verify_result',return_value=self.verification):
            with self.assertRaisesRegex(RuntimeError,'Old input changed'):
                selected.finish(self.sim,self.plan,self.stage)
        self.assertEqual((self.old/'ics.hdf5').read_bytes(),b'changed original IC')
        self.assertFalse((self.backups/self.sim).exists())


if __name__=='__main__':
    unittest.main()
