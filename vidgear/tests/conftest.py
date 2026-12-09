import asyncio
import os

import certifi

# opencv-python wheels bundle FFmpeg+OpenSSL with a build-host CA path (`/ffmpeg_build/cert.pem`),
# so `https://` sources fail certificate verification. Point OpenSSL at certifi's bundle instead.
os.environ.setdefault("SSL_CERT_FILE", certifi.where())


def pytest_asyncio_loop_factories(config, item):
    # SelectorEventLoop: default on Unix, required on Windows (no Proactor)
    return {"selector": asyncio.SelectorEventLoop}
