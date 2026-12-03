"""TritonClient: load with files in the request, binary inference, retries (#144)."""

import base64
import json

import httpx
import numpy as np
import numpy.typing as npt
import pytest

from guardian_layer.mlops.triton.client import (
    TritonClient,
    infer_header,
    triton_client,
)
from guardian_layer.mlops.triton.exceptions import (
    TritonLoadError,
    TritonUnavailableError,
)
from guardian_layer.mlops.triton.schema import TritonErrorResponse

URL = "http://triton.test"
HEADER = "Inference-Header-Content-Length"


def client(
    handler: httpx.MockTransport, retries: int = 3, load_timeout_s: float = 1.0
) -> TritonClient:
    http = httpx.Client(base_url=URL, transport=handler)
    return TritonClient(
        http,
        retries,
        backoff_s=0.0,
        load_timeout_s=load_timeout_s,
        sleep=lambda s: None,
    )


def decode_request(request: httpx.Request) -> npt.NDArray[np.float32]:
    size = int(request.headers[HEADER])
    header = json.loads(request.content[:size])
    tensor = header["inputs"][0]
    assert tensor["datatype"] == "FP32"
    assert header["outputs"][0]["parameters"]["binary_data"] is True
    data = np.frombuffer(request.content[size:], dtype="<f4")
    return data.reshape(tensor["shape"])


def binary_response(probabilities: npt.NDArray[np.float32]) -> httpx.Response:
    raw = probabilities.astype("<f4").tobytes()
    header = json.dumps(
        {
            "outputs": [
                {
                    "name": "output__0",
                    "datatype": "FP32",
                    "shape": list(probabilities.shape),
                    "parameters": {"binary_data_size": len(raw)},
                }
            ]
        }
    ).encode()
    return httpx.Response(200, content=header + raw, headers={HEADER: str(len(header))})


def test_load_body() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200)

    client(httpx.MockTransport(handler)).load(
        "short_window", '{"name": "short_window"}', {"3/model.ubj": b"\x00model"}
    )
    request = seen[0]
    assert request.url.path == "/v2/repository/models/short_window/load"
    parameters = json.loads(request.content)["parameters"]
    assert parameters["config"] == '{"name": "short_window"}'
    assert parameters["file:3/model.ubj"] == base64.b64encode(b"\x00model").decode()


def test_infer_binary_roundtrip_with_nan() -> None:
    features = np.array([[np.nan, 1.0], [2.0, 3.0]], dtype=np.float32)
    answer = np.array([[0.6, 0.4], [0.1, 0.9]], dtype=np.float32)

    def handler(request: httpx.Request) -> httpx.Response:
        sent = decode_request(request)
        assert np.isnan(sent[0, 0])
        np.testing.assert_array_equal(sent[1], features[1])
        return binary_response(answer)

    result = client(httpx.MockTransport(handler)).infer("m", features, 1024)
    np.testing.assert_array_equal(result, answer)
    assert result.dtype == np.float32


def test_infer_batches() -> None:
    features = np.arange(2500 * 2, dtype=np.float32).reshape(2500, 2)
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent = decode_request(request)
        calls.append(sent.shape[0])
        return binary_response(sent[:, :1])  # echo first column

    result = client(httpx.MockTransport(handler)).infer("m", features, 1024)
    assert calls == [1024, 1024, 452]
    np.testing.assert_array_equal(result[:, 0], features[:, 0])


def test_retries_then_unavailable() -> None:
    attempts: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(1)
        return httpx.Response(503)

    with pytest.raises(TritonUnavailableError):
        client(httpx.MockTransport(handler), retries=3).load("m", "{}", {})
    assert len(attempts) == 4


def test_connection_error_retries() -> None:
    attempts: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(1)
        if len(attempts) < 3:
            raise httpx.ConnectError("refused")
        return httpx.Response(200)

    client(httpx.MockTransport(handler)).load("m", "{}", {})
    assert len(attempts) == 3


def test_4xx_fails_fast() -> None:
    attempts: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(1)
        return httpx.Response(400, json={"error": "bad config"})

    with pytest.raises(TritonLoadError, match="bad config"):
        client(httpx.MockTransport(handler)).load("m", "{}", {})
    assert len(attempts) == 1


def test_wait_ready_timeout() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400)

    with pytest.raises(TritonLoadError, match="ready"):
        client(httpx.MockTransport(handler), load_timeout_s=0.05).wait_ready("m")


def test_wait_ready_returns_when_ready() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v2/models/m/ready"
        return httpx.Response(200)

    client(httpx.MockTransport(handler)).wait_ready("m")


def test_unload_failure_is_swallowed() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": "not loaded"})

    assert client(httpx.MockTransport(handler)).unload("m") is None


def test_unreadable_infer_answer_is_a_triton_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"outputs": []})  # JSON, not binary

    with pytest.raises(TritonLoadError, match="infer"):
        client(httpx.MockTransport(handler)).infer(
            "m", np.zeros((1, 2), dtype=np.float32), 1024
        )


def test_429_retries_with_doubling_backoff() -> None:
    slept: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429)

    http = httpx.Client(base_url=URL, transport=httpx.MockTransport(handler))
    triton = TritonClient(
        http, 3, backoff_s=0.5, load_timeout_s=1.0, sleep=slept.append
    )
    with pytest.raises(TritonUnavailableError):
        triton.load("m", "{}", {})
    assert slept == [0.5, 1.0, 2.0]


def test_error_response_json_and_text() -> None:
    assert TritonErrorResponse(400, '{"error": "bad"}').error == "bad"
    assert TritonErrorResponse(500, "oops").error == "oops"


def test_infer_header_shape() -> None:
    header = json.loads(infer_header(np.zeros((2, 3), dtype=np.float32), 24))
    assert header["inputs"][0]["shape"] == [2, 3]
    assert header["inputs"][0]["parameters"]["binary_data_size"] == 24


def test_lifespan_closes_client() -> None:
    with triton_client(URL, 1.0, 0, 0.0, 1.0) as triton:
        assert not triton.http.is_closed
    assert triton.http.is_closed


def test_lifespan_closes_client_on_error() -> None:
    with pytest.raises(ValueError), triton_client(URL, 1.0, 0, 0.0, 1.0) as triton:
        raise ValueError("boom")
    assert triton.http.is_closed
