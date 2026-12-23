"""FIT3D laboratory. Real model parity check runs when FIT3D_ROOT is supplied."""
import os
from pathlib import Path

import numpy as np
import pytest

os.environ['DATABASE_URL'] = 'sqlite:///:memory:'
os.environ['PYTHON_DOTENV_DISABLED'] = '1'
from app import app, db, User, ExerciseLog
from backend.fit3d import predict_smplh, load_model, read_pose_file

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / 'models/pose_svm_fit3d_named28_window_rbf_svm.joblib'
API = '/api/fit3d'


@pytest.fixture
def client(monkeypatch):
    assert app.config['SQLALCHEMY_DATABASE_URI'] == 'sqlite:///:memory:'
    monkeypatch.setitem(app.config, 'TESTING', True)
    with app.app_context():
        db.create_all()
        user = User.query.filter_by(username='fit3d-test').first()
        if user is None:
            user = User(username='fit3d-test', email='fit3d@example.invalid', password_hash='unused')
            db.session.add(user)
            db.session.commit()
        uid = user.get_id()
    c = app.test_client()
    with c.session_transaction() as s:
        s['_user_id'] = uid
        s['_fresh'] = True
    return c


def test_auth_and_disabled(client, monkeypatch):
    monkeypatch.setitem(app.config, 'FIT3D_ROOT', '')
    guest = app.test_client()
    assert guest.get(API+'/clips').status_code == 401
    assert guest.post(API+'/predict', json={}).status_code == 401
    assert client.get(API+'/clips').json['code'] == 'fit3d_disabled'
    assert client.post(API+'/predict', json={'clip_id':'x'}).status_code == 503


@pytest.fixture
def sample(tmp_path, monkeypatch):
    monkeypatch.setitem(app.config, 'FIT3D_ROOT', str(tmp_path))
    for subject, label in [('s09','squat'), ('s10','squat'), ('s09','warmup_1')]:
        path = tmp_path / subject / 'smplh_52' / f'{label}_slice_1.npz'
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, poses=np.zeros((90,156)), mocap_framerate=30,
                 num_frames=90, smpl_type='smplh')
    return tmp_path/'s09/smplh_52/squat_slice_1.npz'


def test_allow_list(client, sample):
    clips = client.get(API+'/clips').json['data']['clips']
    assert [c['id'] for c in clips] == ['s09__squat__slice1']
    for payload in ({'landmarks':[]}, {'clip_id':'x','model':'custom'}, {'clip_id':[]},
                    {'clip_id':'../../secret.npz'}, {'clip_id':'s10__squat__slice1'}):
        assert client.post(API+'/predict',json=payload).status_code in (400,404)
    sample.write_bytes(b'broken')
    response = client.post(API+'/predict',json={'clip_id':clips[0]['id']})
    assert response.status_code == 422
    assert str(sample.parent) not in response.get_data(as_text=True)


@pytest.mark.parametrize('shape', [(90,33,3), (90,99), (90,66), (89,156), (0,156)])
def test_no_landmark_or_short_clip_coercion(shape):
    with pytest.raises(ValueError):
        predict_smplh(np.zeros(shape), fps=30)


def test_bad_metadata_and_values(sample):
    poses = np.zeros((90,156))
    for fps, kind, count in [(30.5,'smplh',90), (30,'smplx',90), (30,'smplh',91)]:
        np.savez(sample, poses=poses, mocap_framerate=fps, num_frames=count, smpl_type=kind)
        with pytest.raises(ValueError):
            read_pose_file(sample)
    poses[0,0] = np.nan
    with pytest.raises(ValueError):
        predict_smplh(poses, fps=30)


def test_model_hash_precedes_deserialization(tmp_path):
    file = tmp_path/'copy.joblib'
    file.write_bytes(b'not the expected model')
    with pytest.raises(ValueError, match='SHA256'):
        load_model(file)


@pytest.mark.skipif(not os.getenv('FIT3D_ROOT'), reason='set FIT3D_ROOT for real data')
def test_matches_reference_cli_without_writing_records(client):
    from scripts.predict_fit3d_pose import predict_clip
    root = Path(os.environ['FIT3D_ROOT'])
    clip = root/'s09/smplh_52/squat_slice_1.npz'
    expected = predict_clip(MODEL, clip)
    listing = client.get(API+'/clips')
    assert listing.status_code == 200
    assert listing.json['data']['source'] == 'fit3d_validation'
    assert any(item['id'] == 's09__squat__slice1' for item in listing.json['data']['clips'])
    with app.app_context():
        before = ExerciseLog.query.count()
    result = client.post(API+'/predict',json={'clip_id':'s09__squat__slice1'})
    assert result.status_code == 200
    data = result.json['data']
    assert data['model_sha256'] == expected['model']['sha256']
    assert data['clip_sha256'] == expected['input']['sha256']
    assert data['source'] == 'fit3d_validation'
    assert data['frames'] == expected['input']['num_frames']
    assert len(data['windows']) == expected['input']['unit_feature_shape'][0]
    assert data['windows'][-1]['end_frame'] == data['frames']
    assert [(p['label'],p['probability']) for p in data['top3']] == [
        (p['label'],p['probability']) for p in expected['prediction']['top3']]
    assert not {'score','reps','accuracy','quality_score','path'} & data.keys()
    with app.app_context():
        assert ExerciseLog.query.count() == before
