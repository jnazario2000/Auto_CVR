import app as app_module

def test_home_page_loads():
    app_module.app.config.update(TESTING=True)
    with app_module.app.test_client() as client:
        resp = client.get('/')
        assert resp.status_code == 200
        assert b'Light Calculator' in resp.data

def test_calculate_addition():
    app_module.app.config.update(TESTING=True)
    with app_module.app.test_client() as client:
        resp = client.post('/calculate', json={'expression': '5 + 3.5'})
        assert resp.status_code == 200
        data = resp.get_json()
        assert data['result'] == 8.5

def test_calculate_complex_expression():
    app_module.app.config.update(TESTING=True)
    with app_module.app.test_client() as client:
        resp = client.post('/calculate', json={'expression': '(2 + 3) * 4 ^ 2'})
        assert resp.status_code == 200
        data = resp.get_json()
        assert data['result'] == 80.0

def test_calculate_division_by_zero():
    app_module.app.config.update(TESTING=True)
    with app_module.app.test_client() as client:
        resp = client.post('/calculate', json={'expression': '10 / 0'})
        assert resp.status_code == 400
        data = resp.get_json()
        assert 'error' in data

def test_calculate_invalid_expression():
    app_module.app.config.update(TESTING=True)
    with app_module.app.test_client() as client:
        resp = client.post('/calculate', json={'expression': '5 + * 2'})
        assert resp.status_code == 400
        data = resp.get_json()
        assert 'error' in data