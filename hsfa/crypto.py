"""Cryptographic primitives used by HSFA-ES and the compared schemes.

All primitives are real implementations:
  * KEM: DHKEM(X25519, HKDF-SHA256) as in RFC 9180 (ephemeral-static X25519)  : pyca/cryptography (OpenSSL)
  * Signatures: Ed25519 (RFC 8032)                                              : pyca/cryptography (OpenSSL)
  * AES-256-GCM, AES-256-CFB, HMAC-SHA256, HKDF-SHA256, PBKDF2, ECDSA/ECDH P-256/P-224, X25519, RSA-2048
                                                                                : pyca/cryptography (OpenSSL)
"""
from __future__ import annotations

import hashlib
import hmac
import os
import struct

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, padding, rsa, x25519
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from cryptography.hazmat.primitives.asymmetric import ed25519  # noqa: E402

# ---------------------------------------------------------------- symmetric

def hkdf(ikm: bytes, info: bytes, length: int = 32, salt: bytes | None = None) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=length, salt=salt, info=info).derive(ikm)


def hmac256(key: bytes, msg: bytes) -> bytes:
    return hmac.new(key, msg, hashlib.sha256).digest()


def ct_eq(a: bytes, b: bytes) -> bool:
    return hmac.compare_digest(a, b)


def sha256(b: bytes) -> bytes:
    return hashlib.sha256(b).digest()


class AEAD:
    """AES-256-GCM with 96-bit nonces; tag is 16 bytes appended to the ciphertext."""

    def __init__(self, key: bytes):
        assert len(key) == 32
        self._a = AESGCM(key)

    def seal(self, nonce: bytes, pt: bytes, ad: bytes) -> bytes:
        return self._a.encrypt(nonce, pt, ad)

    def open(self, nonce: bytes, ct: bytes, ad: bytes) -> bytes:
        return self._a.decrypt(nonce, ct, ad)  # raises InvalidTag


# ---------------------------------------------------------------- public-key primitives of HSFA-ES
# KEM: DHKEM(X25519, HKDF-SHA256) (RFC 9180, Sec. 4.1). The encapsulator creates an ephemeral X25519 key;
# the "ciphertext" is its 32-byte public key; the shared secret binds both public keys.
_RAW = serialization.Encoding.Raw, serialization.PublicFormat.Raw


def _pk_bytes(pk) -> bytes:
    return pk.public_bytes(*_RAW)


def kem_keygen():
    sk = x25519.X25519PrivateKey.generate()
    return _pk_bytes(sk.public_key()), sk.private_bytes(serialization.Encoding.Raw, serialization.PrivateFormat.Raw,
                                                         serialization.NoEncryption())  # (pk, sk)


def _kem_ss(dh: bytes, enc: bytes, pk_r: bytes) -> bytes:
    return hkdf(dh, b"HSFA-ES DHKEM(X25519)" + enc + pk_r, 32)


def kem_encaps(pk: bytes):
    e = x25519.X25519PrivateKey.generate()
    enc = _pk_bytes(e.public_key())
    dh = e.exchange(x25519.X25519PublicKey.from_public_bytes(pk))
    return enc, _kem_ss(dh, enc, pk)  # (ct, ss)


def kem_decaps(sk: bytes, ct: bytes) -> bytes:
    s = x25519.X25519PrivateKey.from_private_bytes(sk)
    dh = s.exchange(x25519.X25519PublicKey.from_public_bytes(ct))
    return _kem_ss(dh, ct, _pk_bytes(s.public_key()))


def sig_keygen():
    sk = ed25519.Ed25519PrivateKey.generate()
    return _pk_bytes(sk.public_key()), sk.private_bytes(serialization.Encoding.Raw, serialization.PrivateFormat.Raw,
                                                         serialization.NoEncryption())  # (pk, sk)


def sig_sign(sk: bytes, m: bytes) -> bytes:
    return ed25519.Ed25519PrivateKey.from_private_bytes(sk).sign(m)


def sig_verify(pk: bytes, m: bytes, s: bytes) -> bool:
    try:
        ed25519.Ed25519PublicKey.from_public_bytes(pk).verify(s, m)
        return True
    except Exception:
        return False


KEM_PK, KEM_CT = 32, 32
SIG_PK, SIG_LEN = 32, 64

# ---------------------------------------------------------------- classical (baselines)

def ecdsa_keygen():
    sk = ec.generate_private_key(ec.SECP256R1())
    return sk.public_key(), sk


def ecdsa_sign(sk, m: bytes) -> bytes:
    return sk.sign(m, ec.ECDSA(hashes.SHA256()))


def ecdsa_verify(pk, m: bytes, s: bytes) -> bool:
    try:
        pk.verify(s, m, ec.ECDSA(hashes.SHA256()))
        return True
    except Exception:
        return False


def x25519_keygen():
    sk = x25519.X25519PrivateKey.generate()
    return sk.public_key(), sk


def x25519_shared(sk, pk) -> bytes:
    return sk.exchange(pk)


def rsa_keygen(bits: int = 2048):
    sk = rsa.generate_private_key(public_exponent=65537, key_size=bits)
    return sk.public_key(), sk


def rsa_sign(sk, m: bytes) -> bytes:
    return sk.sign(m, padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=32), hashes.SHA256())


def rsa_verify(pk, m: bytes, s: bytes) -> bool:
    try:
        pk.verify(s, m, padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=32), hashes.SHA256())
        return True
    except Exception:
        return False


def rsa_encrypt(pk, m: bytes) -> bytes:
    return pk.encrypt(m, padding.OAEP(mgf=padding.MGF1(hashes.SHA256()), algorithm=hashes.SHA256(), label=None))


def rsa_decrypt(sk, c: bytes) -> bytes:
    return sk.decrypt(c, padding.OAEP(mgf=padding.MGF1(hashes.SHA256()), algorithm=hashes.SHA256(), label=None))


def rand(n: int) -> bytes:
    return os.urandom(n)


def u64(x: int) -> bytes:
    return struct.pack(">Q", x)