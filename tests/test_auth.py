from conftest import make_user


def test_signup_rules(client):
    assert client.post("/signup", json={"username": "ab", "password": "secret1"}).status_code == 400
    assert client.post("/signup", json={"username": "bad name!", "password": "secret1"}).status_code == 400
    assert client.post("/signup", json={"username": "harshita", "password": "123"}).status_code == 400
    assert client.post("/signup", json={"username": "Harshita", "password": "secret1"}).status_code == 200
    assert client.post("/signup", json={"username": "harshita", "password": "secret1"}).status_code == 400  # taken


def test_login_and_protected_routes(client):
    client.post("/signup", json={"username": "harshita", "password": "secret1"})
    assert client.get("/me").status_code == 401
    assert client.post("/login", json={"username": "harshita", "password": "wrong-pass"}).status_code == 401
    ok = client.post("/login", json={"username": "harshita", "password": "secret1"})
    assert ok.status_code == 200
    me = client.get("/me", headers={"Authorization": "Bearer " + ok.json()["token"]})
    assert me.status_code == 200 and me.json()["username"] == "harshita"


def test_logout_invalidates_token(client, auth):
    assert client.get("/me", headers=auth).status_code == 200
    client.post("/logout", headers=auth)
    assert client.get("/me", headers=auth).status_code == 401


def test_lockout_after_repeated_failures(client):
    client.post("/signup", json={"username": "harshita", "password": "secret1"})
    for _ in range(5):
        assert client.post("/login", json={"username": "harshita", "password": "nope-nope"}).status_code == 401
    assert client.post("/login", json={"username": "harshita", "password": "secret1"}).status_code == 429


def test_passwords_are_not_stored_in_plain_text(client, tmp_path):
    client.post("/signup", json={"username": "harshita", "password": "my-secret-pass"})
    raw = (tmp_path / "test.db").read_bytes()
    assert b"my-secret-pass" not in raw


def test_preferences_are_validated(client, auth):
    bad_name = client.post("/prefs", headers=auth, json={"assistant_name": "Priya", "voice": "en-US-GuyNeural"})
    bad_voice = client.post("/prefs", headers=auth, json={"assistant_name": "Pal", "voice": "made-up-voice"})
    good = client.post("/prefs", headers=auth, json={"assistant_name": "Friend", "voice": "en-US-AriaNeural"})
    assert (bad_name.status_code, bad_voice.status_code, good.status_code) == (400, 400, 200)
    assert client.get("/me", headers=auth).json()["prefs"]["assistant_name"] == "Friend"


def test_users_cannot_touch_each_others_sessions(client, auth):
    other = make_user(client, "someone_else")
    client.post("/chat", headers=auth, json={"session_id": "mine", "field": "everyday", "text": "hello there my friend"})
    assert client.post("/chat", headers=other, json={"session_id": "mine", "field": "everyday", "text": "hi"}).status_code == 403
    assert client.post("/report", headers=other, json={"session_id": "mine"}).status_code == 403
    client.post("/report", headers=auth, json={"session_id": "mine"})
    assert client.get("/sessions/mine", headers=other).status_code == 404