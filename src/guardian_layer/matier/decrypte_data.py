from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa


def load_private_key(path: str) -> rsa.RSAPrivateKey:

    with open(path, "rb") as file:
        private_key_pem = file.read()

    private_key = serialization.load_pem_private_key(
        private_key_pem,
        password=None
    )

    if not isinstance(private_key, rsa.RSAPrivateKey):
        raise TypeError(
            "The private key is not an RSA private key"
        )

    return private_key


def decrypt_data(
    data: bytes,
    private_key: rsa.RSAPrivateKey
) -> bytes:

    return private_key.decrypt(
        data,
        padding.OAEP(
            mgf=padding.MGF1(
                algorithm=hashes.SHA256()
            ),
            algorithm=hashes.SHA256(),
            label=None
        )
    )
