import copy
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from cicids2017_control import calibrate
from cicids2017_preparation import (MEMBERSHIP, assign_groups, census_groups, ordered_files,
                                   process_file, project, protocol, validate_header)


class NetworkControlTests(unittest.TestCase):
    def test_header_order_name_width_and_unknown_target(self):
        for bad in [b"changed,b,Label", b"b,a,Label", b"a,Label"]:
            with self.assertRaises(ValueError):
                validate_header(bad, ["a","b","Label"])
        raw = b"a,b,Label\n1,2,UNKNOWN\n"
        with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(Path(tmp)/"fixture.zip","w") as z:
            z.writestr("day.csv",raw)
            with self.assertRaisesRegex(ValueError,"Unknown"):
                process_file(z,dict(member="day.csv",labels={"BENIGN":1}),["a","b","Label"],
                             [0,1],{"BENIGN":0},0,0,{},bytearray(),{})

    def test_canonical_groups_conflicts_and_roles(self):
        frame = pd.DataFrame([[80,-0.,2.],[22,0.,2.],[22,1.,2.]])
        x = project(frame,np.arange(3),[1,2])
        table, owners = {}, bytearray()
        groups, keep = assign_groups(x[:2],0,table,owners)
        self.assertEqual(groups.tolist(),[0,0])
        self.assertTrue(keep.all())
        v, keep = assign_groups(x[1:],1,table,owners)
        self.assertEqual(keep.tolist(),[False,True])
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            for role, rows in [("train",[(0,2,0,0,0),(0,3,1,0,0)]),
                               ("validation",[(1,2,1,v[0],2),(1,3,1,v[1],0)]),("test",[])]:
                (p/role).mkdir()
                np.asarray(rows,dtype=MEMBERSHIP).tofile(p/role/"membership.bin")
            counts, overlap = census_groups(p,2,{"BENIGN":0,"attack":1})
            self.assertEqual(counts["train"]["retained"]["conflicting_binary_rows"],2)
            self.assertFalse(any(overlap.values()))

    def test_day_guard_and_threshold_ties(self):
        cfg,manifest = protocol()
        changed = copy.deepcopy(manifest)
        changed["files"][0]["capture_date"]="2017-07-09"
        with self.assertRaises(ValueError):
            ordered_files(cfg,changed)
        with tempfile.TemporaryDirectory() as tmp:
            threshold,count = calibrate(Path(tmp)/"grid.csv",np.array([1,0,1,0]),
                                        np.array([.8,.5,.5,.1]),5)
        self.assertEqual((threshold,count),(.5,4))
