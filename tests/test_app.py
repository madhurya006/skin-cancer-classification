"""The web app from sign-up to result, with a stand-in for the trained model."""
import io
import os
import sys
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope='session')
def web(tmp_path_factory):
    folder = tmp_path_factory.mktemp('app')
    os.environ.update(DB_PATH=str(folder / 'users.db'), FLASK_SECRET_KEY='test', TELEGRAM_BOT_TOKEN='')
    import app as web_app
    web_app.UPLOAD_DIR = str(folder / 'uploads')
    return web_app


@pytest.fixture
def model(web, monkeypatch):
    monkeypatch.setattr(type(web.classifier), 'ready', property(lambda self: True))
    monkeypatch.setattr(web.classifier, 'predict', lambda path: {'label': 'benign', 'confidence': 93.5})


@pytest.fixture
def client(web):
    return web.app.test_client()


def sign_in(client, name='asha', password='a-good-password'):
    client.post('/userreg', data={'name': name, 'password': password, 'phone': '1', 'email': 'a@b.test'})
    return client.post('/userlog', data={'name': name, 'password': password})


def picture(kind='JPEG', size=(60, 40)):
    out = io.BytesIO()
    Image.new('RGB', size, (200, 120, 90)).save(out, kind)
    return out.getvalue()


def analyse(client, data, name='mole.jpg'):
    return client.post('/image', data={'filename': (io.BytesIO(data), name)})


@pytest.mark.parametrize('page', ['/userlog.html', '/graph.html', '/image'])
def test_pages_need_a_login(client, page):
    assert b'Please log in first' in client.get(page).data


def test_wrong_password_and_sql_injection_are_refused(client):
    sign_in(client)
    client.get('/logout')
    for password in ('wrong', "' OR '1'='1"):
        page = client.post('/userlog', data={'name': 'asha', 'password': password})
        assert b'Incorrect Credentials' in page.data


def test_a_username_can_only_be_taken_once(client):
    sign_in(client, 'ravi')
    page = client.post('/userreg', data={'name': 'ravi', 'password': 'another-password', 'phone': '1', 'email': 'x@y.test'})
    assert b'already taken' in page.data


@pytest.mark.parametrize('kind', ['JPEG', 'PNG'])
def test_an_uploaded_image_is_classified_and_shown(client, model, kind):
    sign_in(client)
    page = analyse(client, picture(kind)).get_data(as_text=True)
    assert 'benign' in page
    assert '93.5' in page
    links = [part.split('"')[0] for part in page.split('src="/uploads/')[1:]]
    assert len(links) == 5
    assert all(client.get('/uploads/' + link).status_code == 200 for link in links)


def test_nobody_else_can_open_the_images(web, client, model):
    sign_in(client)
    page = analyse(client, picture()).get_data(as_text=True)
    link = '/uploads/' + page.split('src="/uploads/')[1].split('"')[0]
    other = web.app.test_client()
    assert b'Please log in first' in other.get(link).data
    sign_in(other, 'someone-else')
    assert other.get(link).status_code == 404


@pytest.mark.parametrize('data', [b'', b'not an image', picture()[:50]])
def test_a_file_that_is_not_an_image_gets_a_message(client, model, data):
    sign_in(client)
    assert b'Please choose a JPG or PNG image' in analyse(client, data).data


def test_a_huge_file_gets_a_message(client, model):
    sign_in(client)
    page = analyse(client, b'0' * (11 * 1024 * 1024))
    assert page.status_code == 413
    assert b'larger than 10 MB' in page.data


def test_a_missing_model_is_explained(web, client, monkeypatch):
    monkeypatch.setattr(type(web.classifier), 'ready', property(lambda self: False))
    sign_in(client)
    assert b'trained model is missing' in analyse(client, picture()).data
