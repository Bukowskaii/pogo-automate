"""src.wireless: re-enabling wireless ADB for a USB-connected phone.

    .venv\\Scripts\\python.exe -m unittest discover -s tests -v
"""

import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import adb_client, wireless
from src.adb_client import AdbClient
from tests.test_adb_client import ClientTestBase, FakeAdbExe


class FakePhoneAdb(FakeAdbExe):
    """Adds what wireless setup asks the phone: its wlan0 IP, adbd's TCP
    port, `adb tcpip`, and turning Wi-Fi on. The phone's Wi-Fi address
    only accepts `adb connect` once TCP mode is on."""

    def __init__(self, *a, ip="10.0.0.5", tcp_port="", wifi_on=True, hw="PHONE1", **kw):
        super().__init__(*a, **kw)
        self.ip, self.tcp_port, self.wifi_on, self.hw = ip, tcp_port, wifi_on, hw
        self._sync()

    def _sync(self):
        if self.tcp_port:
            self.reachable[f"{self.ip}:{self.tcp_port}"] = self.hw

    def __call__(self, cmd, capture_output, timeout):
        args = cmd[1:]
        if args[:1] == ["-s"] and args[1] in self.transports:
            rest = args[2:]
            ok = lambda out="": subprocess.CompletedProcess(cmd, 0, out.encode(), b"")
            if rest == ["shell", "ip -o -4 addr show wlan0"]:
                self.calls.append((args[1], rest))
                return ok(f"3: wlan0    inet {self.ip}/24 brd x scope global wlan0\n" if self.wifi_on else "")
            if rest == ["shell", "getprop service.adb.tcp.port"]:
                self.calls.append((args[1], rest))
                return ok(self.tcp_port + "\n")
            if rest == ["shell", "cmd wifi set-wifi-enabled enabled"]:
                self.calls.append((args[1], rest))
                self.wifi_on = True
                return ok()
            if rest[:1] == ["tcpip"]:
                self.calls.append((args[1], rest))
                self.tcp_port = rest[1]
                self._sync()
                return ok(f"restarting in TCP mode port: {rest[1]}\n")
        return super().__call__(cmd, capture_output, timeout)


class EnsureWirelessTests(ClientTestBase):
    def setUp(self):
        super().setUp()
        p = mock.patch.object(wireless.time, "sleep", lambda s: None)
        p.start()
        self.addCleanup(p.stop)

    def run_ensure(self, fake):
        adb = self.client(fake, "PHONE1")
        return wireless.ensure_wireless(adb, "PHONE1", log=lambda m: None)

    def tcpip_calls(self, fake):
        return [c for c in fake.calls if c[1][:1] == ["tcpip"]]

    def test_after_reboot_re_enables_tcp_mode_and_remembers(self):
        fake = FakePhoneAdb({"PHONE1": ("PHONE1", "device")}, tcp_port="")
        self.assertEqual(self.run_ensure(fake), "10.0.0.5:5555")
        self.assertEqual(self.tcpip_calls(fake), [("PHONE1", ["tcpip", "5555"])])
        self.assertEqual(adb_client.load_wireless_devices(self.store), {"PHONE1": "10.0.0.5:5555"})

    def test_already_wireless_does_nothing(self):
        fake = FakePhoneAdb({"PHONE1": ("PHONE1", "device"), "10.0.0.5:5555": ("PHONE1", "device")},
                            tcp_port="5555")
        self.assertEqual(self.run_ensure(fake), "10.0.0.5:5555")
        self.assertEqual(self.tcpip_calls(fake), [])
        self.assertFalse(any(c[1][:1] == ["connect"] for c in fake.calls))

    def test_not_on_usb_does_nothing(self):
        fake = FakePhoneAdb({}, tcp_port="")
        self.assertIsNone(self.run_ensure(fake))
        self.assertEqual(self.tcpip_calls(fake), [])

    def test_another_phones_wifi_link_does_not_count(self):
        fake = FakePhoneAdb({"PHONE1": ("PHONE1", "device"), "10.0.0.9:5555": ("OTHER", "device")},
                            tcp_port="")
        self.assertEqual(self.run_ensure(fake), "10.0.0.5:5555")
        self.assertEqual(len(self.tcpip_calls(fake)), 1)

    def test_tcp_mode_still_on_just_reconnects(self):
        adb_client.remember_wireless_address("PHONE1", "10.0.0.5:5555", self.store)
        fake = FakePhoneAdb({"PHONE1": ("PHONE1", "device")}, tcp_port="5555")
        self.assertEqual(self.run_ensure(fake), "10.0.0.5:5555")
        self.assertEqual(self.tcpip_calls(fake), [])

    def test_ip_changed_since_remembered(self):
        adb_client.remember_wireless_address("PHONE1", "10.0.0.7:5555", self.store)
        fake = FakePhoneAdb({"PHONE1": ("PHONE1", "device")}, ip="10.0.0.5", tcp_port="5555")
        self.assertEqual(self.run_ensure(fake), "10.0.0.5:5555")
        self.assertEqual(adb_client.load_wireless_devices(self.store), {"PHONE1": "10.0.0.5:5555"})

    def test_turns_wifi_on_when_off(self):
        fake = FakePhoneAdb({"PHONE1": ("PHONE1", "device")}, tcp_port="", wifi_on=False)
        self.assertEqual(self.run_ensure(fake), "10.0.0.5:5555")
        self.assertIn(("PHONE1", ["shell", "cmd wifi set-wifi-enabled enabled"]), fake.calls)

    def test_unreachable_address_raises(self):
        fake = FakePhoneAdb({"PHONE1": ("PHONE1", "device")}, tcp_port="")
        fake._sync = lambda: None  # PC can't reach the phone over Wi-Fi
        with self.assertRaises(wireless.WirelessSetupError):
            self.run_ensure(fake)


if __name__ == "__main__":
    unittest.main()
