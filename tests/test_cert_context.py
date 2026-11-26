from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from datasets.cert_context import COLUMNS, VARIANT, augment_preparation, ratio_values, validate_variant
from datasets.cert_experiments import prepare_cert_frame,transform
from datasets.cert_file_usb import ROLLING_POLICY
from datasets.cert_validation import development_folds
from experiment import candidate,seal,verify
from experiment_tracking import file_sha256
from inference import load_frozen_run
from run_cert_operating_point import assess_operating_candidate,freeze_operating_candidate
from run_frozen_diagnostics import no_training
from utils import load_json


def fixture(root):
    from test_cert_file_usb import CertFileUSBTests
    root=Path(root);root.mkdir(exist_ok=True)
    source,frame,context,contract,config=CertFileUSBTests().fixture(root)
    days=pd.to_datetime(frame.date).dt.day.to_numpy()
    frame['file_off_hours_events']=frame.file_events//2
    frame['device_events']=frame.connect_count*2
    frame['device_off_hours_events']=frame.connect_count
    frame['email_events']=days%4+1
    frame['email_external_message_count']=frame.email_events//2
    frame['email_internal_recipient_count']=frame.email_events
    frame['email_external_recipient_count']=days%3
    frame.to_csv(source/'account_days.csv',index=False);seal(source)
    folded,provenance=next(development_folds(frame,n_splits=3,calibration_splits=3))
    config['features']['history_policy']=ROLLING_POLICY
    from test_cert_model_variants import BOOST
    config['baseline']['hist_gradient_boosting']=deepcopy(BOOST)
    config['lstm_autoencoder'].update(epochs=1,hidden_size=4,batch_size=16)
    prep=prepare_cert_frame(folded,context,contract,config,source,root,development=provenance)
    return source,folded,context,prep,config


class ContextFeatureTests(unittest.TestCase):
    def test_four_formulas_zero_denominators_and_provenance_independence(self):
        rows=pd.DataFrame(dict(file_off_hours_events=[0,2],file_events=[0,8],device_off_hours_events=[0,3],device_events=[0,4],
            email_external_message_count=[0,2],email_events=[0,5],email_internal_recipient_count=[0,6],email_external_recipient_count=[0,4]))
        expected=np.array([[0,0,0,0],[.25,.75,.4,.4]])
        pd.testing.assert_frame_equal(ratio_values(rows),pd.DataFrame(expected,columns=COLUMNS))
        pd.testing.assert_frame_equal(ratio_values(rows.assign(label=[1,0],account_id=['secret','other'],answer_key=['x','y'])),ratio_values(rows))
        for invalid in [rows.assign(file_events=-1),rows.assign(file_off_hours_events=np.nan),rows.assign(file_off_hours_events=[1,9])]:
            with self.assertRaises(ValueError):ratio_values(invalid)

    def test_fit_only_scaling_and_exact_common_values_survive_csv_boundaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);_,raw,_,base,_=fixture(root)
            before={p.name:file_sha256(p) for p in base.iterdir() if p.is_file()}
            added=augment_preparation(base,raw,root);state=load_json(added/'feature_state.json');old=load_json(base/'feature_state.json')
            expected=ratio_values(raw.loc[raw.split.eq('train')]).to_numpy()
            np.testing.assert_array_equal(state['mean'][-4:],expected.mean(axis=0))
            for role in ('train','validation','assessment'):
                a,b=pd.read_csv(base/(role+'.csv')),pd.read_csv(added/(role+'.csv'))
                np.testing.assert_array_equal(a.to_numpy(),b[a.columns].to_numpy())
            for key in ('columns','mean','scale'):
                self.assertEqual(state[key][:-4],old[key])
            for key in set(old)-{'columns','mean','scale'}:self.assertEqual(state[key],old[key])
            altered=raw.copy();held=altered.split.ne('train')
            altered.loc[held,'email_external_recipient_count']+=100
            again=augment_preparation(base,altered,root);other=load_json(again/'feature_state.json')
            self.assertEqual(state['mean'],other['mean']);self.assertEqual(state['scale'],other['scale'])
            np.testing.assert_array_equal(pd.read_csv(added/'train.csv').to_numpy(),pd.read_csv(again/'train.csv').to_numpy())
            self.assertEqual(before,{p.name:file_sha256(p) for p in base.iterdir() if p.is_file()})
            verify(added);verify(again)

    def test_context_contract_and_frozen_hgb_replay_reject_bad_schema(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);_,raw,_,base,_=fixture(root);added=augment_preparation(base,raw,root)
            trained=candidate(added,root,'hist_gradient_boosting');runtime=load_frozen_run(trained)
            self.assertEqual(len(runtime.spec.feature_columns),79)
            self.assertEqual(runtime.spec.feature_policy,VARIANT)
            self.assertEqual(load_json(added/'contract.json')['feature_variant'],VARIANT)
            frozen=freeze_operating_candidate(trained,added,root)
            with no_training():assessed=assess_operating_candidate(frozen,added,root)
            verify(assessed)
            contract,config,state=[load_json(added/n) for n in ('contract.json','config.json','feature_state.json')]
            bad=deepcopy(state);bad['context_ratios']['formulas'].reverse()
            with self.assertRaises(ValueError):validate_variant(contract,config,bad)
            with self.assertRaises(ValueError):validate_variant(contract,{**config,'features':{'history_policy':ROLLING_POLICY}},state)

    def test_extended_frozen_transform_is_label_independent_and_matches_prepared_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);_,raw,context,base,_=fixture(root)
            added=augment_preparation(base,raw,root);state=load_json(added/'feature_state.json')
            with no_training():
                values=transform(raw,context,state)
                flipped=transform(raw.assign(label=1-raw.label),context,state)
            np.testing.assert_array_equal(values.to_numpy(),flipped.to_numpy())
            actual=values.copy();actual.index=raw.item_id
            for role in ('train','validation','assessment'):
                frame=pd.read_csv(added/(role+'.csv'))
                np.testing.assert_array_equal(actual.loc[frame.event_id].to_numpy(),frame[state['columns']].to_numpy(np.float32))

    def test_lstm_checkpoint_and_both_score_policies_freeze_before_fp_profiles(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);_,_,_,base,config=fixture(root)
            for policy in ('window_mean_mse_v1','endpoint_mean_mse_v2'):
                config['lstm_autoencoder']['score_policy']=policy
                config_path=root/'lstm.json';config_path.write_text(json.dumps(config))
                trained=candidate(base,root,'lstm_autoencoder',config_path)
                original=file_sha256(trained/'model.pt');threshold=load_json(trained/'selection.json')['threshold']
                frozen=freeze_operating_candidate(trained,base,root)
                self.assertEqual(file_sha256(frozen/'model.pt'),original)
                choices=load_json(frozen/'operating_points.json')
                self.assertEqual(choices['legacy_f1']['threshold'],threshold)
                self.assertEqual(set(choices),{'legacy_f1','fp1_per_1000','fp2_per_1000'})
                with self.assertRaisesRegex(ValueError,'Explicit'):load_frozen_run(frozen)
                with no_training(),patch('run_cert_operating_point.select_operating_points',side_effect=AssertionError('recalibration')):
                    assessment=assess_operating_candidate(frozen,base,root)
                    loaded=load_frozen_run(frozen,profile='fp1_per_1000')
                self.assertEqual(loaded.spec.score_policy,policy);verify(assessment)
                self.assertEqual(file_sha256(trained/'model.pt'),original)


if __name__=='__main__':unittest.main()
