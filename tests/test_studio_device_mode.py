"""Search diagnostic tests using CPU stubs, independent of available accelerators."""

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from selfplay.search import batch, metal
from selfplay.studio.devices import _search_details


class TestSearchDetails(TestCase):
    def test_pinning_and_blocking_fallback(self):
        # NVIDIA and AMD both use the cuda device type. A blocking fallback
        # must stay a successful diagnostic without querying the driver again.
        pinned = Mock(return_value=True)
        transfer = SimpleNamespace(non_blocking=True, host=SimpleNamespace(is_pinned=pinned))
        probe = SimpleNamespace(device=SimpleNamespace(type="cuda"), _upload=transfer)
        self.assertEqual(_search_details(probe)["search_upload"], "pinned")
        transfer.non_blocking = False
        self.assertEqual(_search_details(probe)["search_upload"], "blocking")
        pinned.assert_called_once_with()

    def test_unverified_pinning_does_not_invalidate_prediction(self):
        pinned = Mock(return_value=False)
        transfer = SimpleNamespace(non_blocking=True, host=SimpleNamespace(is_pinned=pinned))
        probe = SimpleNamespace(device=SimpleNamespace(type="cuda"), _upload=transfer)
        self.assertEqual(_search_details(probe)["search_upload"], "unverified")
        pinned.side_effect = RuntimeError("Driver does not support this query")
        self.assertEqual(_search_details(probe)["search_upload"], "unverified")
        probe._upload = None
        self.assertEqual(_search_details(probe)["search_upload"], "unverified")

    def test_other_search_devices_do_not_check_pin_state(self):
        for kind in ("cpu", "mps"):
            probe = SimpleNamespace(device=SimpleNamespace(type=kind))
            self.assertIsNone(_search_details(probe)["search_upload"])

    def test_mps_installation_check_catches_older_extensions(self):
        gpu = SimpleNamespace(device=SimpleNamespace(type="mps"))
        cpu = SimpleNamespace(device=SimpleNamespace(type="cpu"))
        self.assertIsNone(_search_details(cpu)["winograd_support"])
        with (
            patch.dict("os.environ", SELFPLAY_NO_METAL="0", SELFPLAY_MPS_WINOGRAD="auto"),
            patch.object(metal.torch, "__version__", "2.10.0+local"),
            patch.object(metal, "_metal", SimpleNamespace()),
        ):
            self.assertEqual(_search_details(gpu)["winograd_support"], "missing")
            metal._metal._create_winograd = Mock()
            self.assertEqual(_search_details(gpu)["winograd_support"], "available")
            with patch.object(metal.torch, "__version__", "2.9.0"):
                self.assertEqual(_search_details(gpu)["winograd_support"], "runtime")
            with patch.dict("os.environ", SELFPLAY_MPS_WINOGRAD="off"):
                self.assertEqual(_search_details(gpu)["winograd_support"], "disabled")
            with patch.dict("os.environ", SELFPLAY_NO_METAL="1"):
                self.assertEqual(_search_details(gpu)["winograd_support"], "disabled")
            metal._metal._create_winograd.assert_not_called()

    def test_native_four_requires_both_integrations(self):
        probe = SimpleNamespace(device=SimpleNamespace(type="cpu"))
        for tree in (None, object()):
            for four in (None, object()):
                with (
                    patch.object(batch, "_puct", tree),
                    patch.object(batch, "_connect4_kernel", return_value=four) as kernel,
                ):
                    details = _search_details(probe)
                self.assertIs(details["native_tree_available"], tree is not None)
                self.assertIs(
                    details["native_connect4_available"], tree is not None and four is not None
                )
                self.assertEqual(kernel.call_count, int(tree is not None))
