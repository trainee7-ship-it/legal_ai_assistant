from app.core.security import hash_password, pwd_context, verify_password


def test_long_password_suffix_is_significant() -> None:
    prefix = "A" * 72
    hashed = hash_password(prefix + "correct")
    assert verify_password(prefix + "correct", hashed)
    assert not verify_password(prefix + "incorrect", hashed)


def test_unicode_password_and_legacy_bcrypt() -> None:
    password = "पासवर्ड" * 20
    assert verify_password(password, hash_password(password))
    assert not verify_password(password + "x", hash_password(password))
    assert pwd_context is not None
    legacy = pwd_context.hash("old-short-password", scheme="bcrypt")
    assert verify_password("old-short-password", legacy)
    assert not verify_password("A" * 80, legacy)
