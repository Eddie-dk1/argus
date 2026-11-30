import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np

from ids2018_preparation import ROLES, save, verify_saved


class SavedRoleChecks(unittest.TestCase):
    def test_replayed_tensors_refuse_cross_role_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            save(root/"preparation.json", {"features":["bytes","duration"],
                                           "census":[dict(role=r, kept=2) for r in ROLES]})
            for i, role in enumerate(ROLES):
                folder = root/role
                folder.mkdir()
                np.array([[i+1, 0], [i+1, 0]],dtype="<f4").tofile(folder/"X.bin")
                (folder/"membership.csv").write_text("row\n2\n3\n")
            path = root/"test/X.bin"
            original = path.read_bytes()
            path.write_bytes((root/"train/X.bin").read_bytes())
            with self.assertRaisesRegex(ValueError, "Cross-role duplicate"):
                verify_saved(root)
            self.assertFalse((root/"verified.json").exists())
            path.write_bytes(original)
            verify_saved(root)
            self.assertIn(hashlib.sha256(original).hexdigest(),(root/"verified.json").read_text())
