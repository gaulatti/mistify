"""Unit tests for the protoc-generated gRPC surface the server exposes.

`src/grpc/mistify/operations_pb2*.py` are generated from
proto/mistify/operations.proto. These tests pin what the server relies on from
them: every RPC path, the request and response types bound to each path, the
UNIMPLEMENTED default servicer behaviour, and the import-time guards. Channels,
servers, the experimental call helper and the descriptor pool are mocks, so no
socket is opened and the process-wide protobuf pool is never modified.
"""

from __future__ import annotations

import importlib.util
import re
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import grpc
import grpc.experimental
import pytest
from google.protobuf import descriptor as protobuf_descriptor
from google.protobuf import descriptor_pool as protobuf_descriptor_pool
from google.protobuf.internal import builder as protobuf_builder

from src.grpc.mistify import operations_pb2 as pb2
from src.grpc.mistify import operations_pb2_grpc as pb2_grpc

STUB_DIR = Path(pb2.__file__).parent
PB2_PATH = STUB_DIR / "operations_pb2.py"
PB2_GRPC_PATH = STUB_DIR / "operations_pb2_grpc.py"

OPERATIONS_SERVICE = "mistify.operations.MistifyOperations"
MONITOR_SERVICE = "mistify.operations.MonitorIngest"

# RPC name -> (request type, response type), as declared in operations.proto.
OPERATIONS_RPCS = {
    "AnalyzePosts": ("AnalyzePostsRequest", "EnqueueAnalysisResponse"),
    "DetectLanguage": ("DetectLanguageRequest", "EnqueueAnalysisResponse"),
    "ClassifyContent": ("ClassifyContentRequest", "EnqueueAnalysisResponse"),
    "TranslateText": ("TranslateTextRequest", "EnqueueAnalysisResponse"),
    "EmbedText": ("EmbedTextRequest", "EnqueueAnalysisResponse"),
    "ClusterPost": ("ClusterPostRequest", "EnqueueAnalysisResponse"),
    "GenerateScoutQueries": ("ScoutQueryRequest", "ScoutQueryResponse"),
    "RankScoutCandidates": ("ScoutRankRequest", "ScoutRankResponse"),
}
MONITOR_RPCS = {
    "ReceiveAnalysisResult": ("AnalysisResultRequest", "AnalysisResultResponse"),
}


def _exec_copy(path: Path, name: str) -> types.ModuleType:
    """Execute a generated module's source again under a private module name."""

    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- operations_pb2 ------------------------------------------------------------

def test_messages_round_trip_through_the_wire_format():
    request = pb2.AnalyzePostsRequest(classification_labels=["news"], force=True)
    request.context.service = "caller"
    request.items.add(idempotency_key="k1").post.update({"id": "p1"})

    decoded = pb2.AnalyzePostsRequest.FromString(request.SerializeToString())

    assert decoded == request
    assert decoded.items[0].post["id"] == "p1"
    services = pb2.DESCRIPTOR.services_by_name
    assert set(services["MistifyOperations"].methods_by_name) == set(OPERATIONS_RPCS)
    assert set(services["MonitorIngest"].methods_by_name) == set(MONITOR_RPCS)


def test_pure_python_descriptors_get_their_serialized_offsets(monkeypatch):
    """With the pure-Python protobuf runtime the module records descriptor offsets."""

    names = set(re.findall(r"_globals\['(\w+)'\]", PB2_PATH.read_text()))
    file_descriptor = MagicMock(name="file_descriptor")
    pool = MagicMock(name="pool")
    pool.AddSerializedFile.return_value = file_descriptor

    def build_top(descriptor, module_name, module_globals):
        assert descriptor is file_descriptor
        assert module_name == "mistify.operations_pb2"
        for name in names:
            module_globals[name] = MagicMock(name=name)

    monkeypatch.setattr(protobuf_descriptor, "_USE_C_DESCRIPTORS", False)
    monkeypatch.setattr(protobuf_descriptor_pool, "Default", lambda: pool)
    monkeypatch.setattr(protobuf_builder, "BuildMessageAndEnumDescriptors", MagicMock())
    monkeypatch.setattr(protobuf_builder, "BuildTopDescriptorsAndMessages", build_top)

    module = _exec_copy(PB2_PATH, "_operations_pb2_pure_python")

    pool.AddSerializedFile.assert_called_once()
    assert module.DESCRIPTOR is file_descriptor
    assert file_descriptor._loaded_options is None
    assert module._HTTPCALLBACK_HEADERSENTRY._loaded_options is None
    assert module._HTTPCALLBACK_HEADERSENTRY._serialized_options == b"8\001"
    assert (module._HTTPCALLBACK._serialized_start, module._HTTPCALLBACK._serialized_end) == (79, 218)
    assert module._MISTIFYOPERATIONS._serialized_start < module._MISTIFYOPERATIONS._serialized_end
    assert module._MONITORINGEST._serialized_end > module._MISTIFYOPERATIONS._serialized_end


# --- operations_pb2_grpc: import-time version guard --------------------------------

def test_grpc_without_a_version_helper_refuses_to_import(monkeypatch):
    monkeypatch.setitem(sys.modules, "grpc._utilities", types.ModuleType("grpc._utilities"))

    with pytest.raises(RuntimeError, match="depends on grpcio>=") as raised:
        _exec_copy(PB2_GRPC_PATH, "_operations_pb2_grpc_no_utilities")

    assert grpc.__version__ in str(raised.value)


def test_grpc_older_than_the_generated_code_refuses_to_import(monkeypatch):
    utilities = types.ModuleType("grpc._utilities")
    utilities.first_version_is_lower = lambda installed, generated: True
    monkeypatch.setitem(sys.modules, "grpc._utilities", utilities)

    with pytest.raises(RuntimeError, match=re.escape(pb2_grpc.GRPC_GENERATED_VERSION)):
        _exec_copy(PB2_GRPC_PATH, "_operations_pb2_grpc_old_grpc")


# --- operations_pb2_grpc: client stubs ---------------------------------------------

@pytest.mark.parametrize(
    ("stub_class", "service", "rpcs"),
    [
        (pb2_grpc.MistifyOperationsStub, OPERATIONS_SERVICE, OPERATIONS_RPCS),
        (pb2_grpc.MonitorIngestStub, MONITOR_SERVICE, MONITOR_RPCS),
    ],
)
def test_client_stubs_bind_each_rpc_path_to_its_types(stub_class, service, rpcs):
    channel = MagicMock(name="channel")
    channel.unary_unary.side_effect = lambda path, **kwargs: (path, kwargs)

    stub = stub_class(channel)

    assert channel.unary_unary.call_count == len(rpcs)
    for rpc, (request_type, response_type) in rpcs.items():
        path, kwargs = getattr(stub, rpc)
        assert path == f"/{service}/{rpc}"
        assert kwargs["request_serializer"] == getattr(pb2, request_type).SerializeToString
        assert kwargs["response_deserializer"] == getattr(pb2, response_type).FromString
        assert kwargs["_registered_method"] is True


# --- operations_pb2_grpc: servicer defaults and registration -----------------------

@pytest.mark.parametrize(
    ("servicer_class", "rpc"),
    [(pb2_grpc.MistifyOperationsServicer, rpc) for rpc in OPERATIONS_RPCS]
    + [(pb2_grpc.MonitorIngestServicer, rpc) for rpc in MONITOR_RPCS],
)
def test_default_servicer_methods_answer_unimplemented(servicer_class, rpc):
    context = MagicMock(name="context")

    with pytest.raises(NotImplementedError, match="Method not implemented!"):
        getattr(servicer_class(), rpc)(MagicMock(name="request"), context)

    context.set_code.assert_called_once_with(grpc.StatusCode.UNIMPLEMENTED)
    context.set_details.assert_called_once_with("Method not implemented!")


@pytest.mark.parametrize(
    ("register", "servicer_class", "service", "rpcs"),
    [
        (
            pb2_grpc.add_MistifyOperationsServicer_to_server,
            pb2_grpc.MistifyOperationsServicer,
            OPERATIONS_SERVICE,
            OPERATIONS_RPCS,
        ),
        (
            pb2_grpc.add_MonitorIngestServicer_to_server,
            pb2_grpc.MonitorIngestServicer,
            MONITOR_SERVICE,
            MONITOR_RPCS,
        ),
    ],
)
def test_registration_routes_each_rpc_to_the_servicer(register, servicer_class, service, rpcs):
    servicer = servicer_class()
    server = MagicMock(name="server")

    register(servicer, server)

    (generic_handlers,), _ = server.add_generic_rpc_handlers.call_args
    assert len(generic_handlers) == 1
    assert generic_handlers[0].service_name() == service
    (registered_service, handlers), _ = server.add_registered_method_handlers.call_args
    assert registered_service == service
    assert handlers.keys() == rpcs.keys()
    for rpc, (request_type, response_type) in rpcs.items():
        handler = handlers[rpc]
        assert handler.unary_unary == getattr(servicer, rpc)
        assert handler.request_deserializer == getattr(pb2, request_type).FromString
        assert handler.response_serializer == getattr(pb2, response_type).SerializeToString


# --- operations_pb2_grpc: experimental one-shot calls ------------------------------

@pytest.mark.parametrize(
    ("api_class", "service", "rpc", "types_"),
    [(pb2_grpc.MistifyOperations, OPERATIONS_SERVICE, rpc, t) for rpc, t in OPERATIONS_RPCS.items()]
    + [(pb2_grpc.MonitorIngest, MONITOR_SERVICE, rpc, t) for rpc, t in MONITOR_RPCS.items()],
)
def test_experimental_calls_pass_every_option_through(monkeypatch, api_class, service, rpc, types_):
    unary_unary = MagicMock(name="unary_unary", return_value="reply")
    monkeypatch.setattr(grpc.experimental, "unary_unary", unary_unary)
    request = MagicMock(name="request")
    credentials = MagicMock(name="channel_credentials")
    call_credentials = MagicMock(name="call_credentials")

    reply = getattr(api_class, rpc)(
        request,
        "mistify.invalid:50051",
        options=(("grpc.lb_policy_name", "pick_first"),),
        channel_credentials=credentials,
        call_credentials=call_credentials,
        insecure=True,
        compression=grpc.Compression.Gzip,
        wait_for_ready=True,
        timeout=2.5,
        metadata=(("x-request-id", "r1"),),
    )

    assert reply == "reply"
    request_type, response_type = types_
    unary_unary.assert_called_once_with(
        request,
        "mistify.invalid:50051",
        f"/{service}/{rpc}",
        getattr(pb2, request_type).SerializeToString,
        getattr(pb2, response_type).FromString,
        (("grpc.lb_policy_name", "pick_first"),),
        credentials,
        True,
        call_credentials,
        grpc.Compression.Gzip,
        True,
        2.5,
        (("x-request-id", "r1"),),
        _registered_method=True,
    )
