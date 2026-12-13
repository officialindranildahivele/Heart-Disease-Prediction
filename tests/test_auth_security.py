import sqlite3

from werkzeug.security import check_password_hash

import database


def test_fix_database_hashes_legacy_passwords_once(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    connection = sqlite3.connect("patients.db")
    connection.execute(
        "CREATE TABLE users (id INTEGER PRIMARY KEY, username TEXT, password TEXT)"
    )
    connection.execute(
        "INSERT INTO users (username, password) VALUES (?, ?)",
        ("legacy-user", "plain-text-password"),
    )
    connection.execute("CREATE TABLE predictions (id INTEGER PRIMARY KEY)")
    connection.commit()
    connection.close()

    database.fix_database()

    connection = sqlite3.connect("patients.db")
    stored_password = connection.execute(
        "SELECT password FROM users WHERE username = ?",
        ("legacy-user",),
    ).fetchone()[0]
    connection.close()

    assert stored_password != "plain-text-password"
    assert check_password_hash(stored_password, "plain-text-password")
    assert not check_password_hash(stored_password, "incorrect-password")

    database.fix_database()

    connection = sqlite3.connect("patients.db")
    migrated_password = connection.execute(
        "SELECT password FROM users WHERE username = ?",
        ("legacy-user",),
    ).fetchone()[0]
    connection.close()

    assert migrated_password == stored_password
