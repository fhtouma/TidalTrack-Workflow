"""Regression coverage for Gadget4's quantized snapshot output times."""
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np

import pipeline


PARAMETERS = dict(ComovingIntegrationOn=0,OutputListOn=0,TimeBegin=0.,TimeMax=20.,
                  TimeBetSnapshot=.02,MaxSizeTimestep=.01,TimeOfFirstSnapshot=0.)


class OutputScheduleTests(unittest.TestCase):
    def test_known_long_run_output_times(self):
        times = pipeline.gadget_output_schedule(PARAMETERS,set())
        self.assertEqual(len(times),1001)
        np.testing.assert_array_equal(times[:5],[0.,.01953125,.0390625,.05859375,.078125])
        self.assertEqual(times[10],.1953125)
        self.assertEqual(times[100],2.001953125)
        self.assertEqual(times[500],10.)
        self.assertEqual(times[-1],20.)
        self.assertTrue((np.diff(times)>0).all())

    def test_short_smoke_run_can_hide_the_quantization(self):
        p=dict(PARAMETERS,TimeMax=.04)
        np.testing.assert_array_equal(pipeline.gadget_output_schedule(p,set()),[0.,.02,.04])


class SnapshotValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory(prefix='gadget_snapshot_validation_')
        cls.run_dir=Path(cls.temp.name)
        snaps=cls.run_dir/'snapshots';snaps.mkdir()
        cls.counts=np.array([0,2,0,0,1,0],dtype=np.uint64)
        cls.times=pipeline.gadget_output_schedule(PARAMETERS,set())
        with h5py.File(cls.run_dir/'ics.hdf5','w') as f:
            f.create_group('Header').attrs['NumPart_Total']=cls.counts
            for t,n,offset in [(1,2,0),(4,1,2)]:
                g=f.create_group(f'PartType{t}')
                g['Coordinates']=np.zeros((n,3))
                g['ParticleIDs']=np.arange(offset+1,offset+n+1)
        for i,time in enumerate(cls.times):
            with h5py.File(snaps/f'snap_{i:03d}.hdf5','w') as f:
                h=f.create_group('Header');h.attrs['Time']=time;h.attrs['NumPart_Total']=cls.counts
                if i==0:
                    p=f.create_group('Parameters')
                    for k,v in PARAMETERS.items():p.attrs[k]=v
                    f.create_group('Config')
                for t,n,offset in [(1,2,0),(4,1,2)]:
                    g=f.create_group(f'PartType{t}');g['Coordinates']=np.zeros((n,3))
                    g['ParticleIDs']=np.arange(offset+1,offset+n+1)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_complete_quantized_run_passes(self):
        pipeline.validate_gadget(self.run_dir)

    def test_incorrect_nominal_time_is_still_rejected(self):
        path=self.run_dir/'snapshots/snap_001.hdf5'
        try:
            with h5py.File(path,'r+') as f:f['Header'].attrs['Time']=.02
            with self.assertRaisesRegex(RuntimeError,'Unexpected time'):
                pipeline.validate_gadget(self.run_dir)
        finally:
            with h5py.File(path,'r+') as f:f['Header'].attrs['Time']=self.times[1]

    def test_incomplete_snapshot_set_is_rejected(self):
        path=self.run_dir/'snapshots/snap_500.hdf5';saved=path.with_suffix('.saved')
        path.rename(saved)
        try:
            with self.assertRaises(FileNotFoundError):pipeline.validate_gadget(self.run_dir)
        finally:
            saved.rename(path)

    def test_particle_count_error_is_still_rejected(self):
        path=self.run_dir/'snapshots/snap_001.hdf5'
        try:
            with h5py.File(path,'r+') as f:f['Header'].attrs['NumPart_Total']=self.counts+1
            with self.assertRaisesRegex(RuntimeError,'Particle counts changed'):
                pipeline.validate_gadget(self.run_dir)
        finally:
            with h5py.File(path,'r+') as f:f['Header'].attrs['NumPart_Total']=self.counts


if __name__=='__main__':
    unittest.main()
