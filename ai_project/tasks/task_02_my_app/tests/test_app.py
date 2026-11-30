import app as app_module


def test_home_page_loads():
    app_module.app.config.update(TESTING=True)
    with app_module.app.test_client() as client:
        resp = client.get('/')
        assert resp.status_code in (200, 302)
